"""Encoder-output cache across memory levels, promoted by access frequency (Part J, step 2).

Why the encoder output
──────────────────────
Whisper's encoder turns one 30 s window of log-mel features into a fixed-size matrix (1,500 frames x model width:
384 for tiny, 512 for base). It depends only on the audio window and the model, not on any decoding setting, and
after Part I it is 40-48% of all processing time. Any repeat of the same window (a decoding sweep, a re-run, a
popular file) can skip it. The output is large (2.3 MB for tiny, 3.1 MB for base, float32), so where it is kept
matters: that is the memory hierarchy.

Levels (lookup goes top to bottom; the first level that has it answers)
───────────────────────────────────────────────────────────────────────
  ram     in-process LRU, byte budget (ENCODER_CACHE_RAM_MB). Sub-millisecond. Lost on restart; per worker process.
  disk    local directory (ENCODER_CACHE_DIR), byte budget (ENCODER_CACHE_DISK_MB), least recently used evicted
          first. Milliseconds. Survives restarts; shared by every worker on the machine.
  object  the storage backend (S3/MinIO or local), under encoder/ (ENCODER_CACHE_OBJECT=true). Tens of ms.
          Shared across machines. Off by default.
  miss    the encoder runs; the result is written to disk (and object) at once, write-through, so a crash loses
          nothing and other workers can use it.

Access frequency
────────────────
Every key's requests are counted, cached or not. An item enters RAM only on its ADMIT_AFTER-th request (default
2): a stream of new files then never evicts the items that are actually reused (a one-hit-wonder filter, as in
2Q/TinyLFU). A disk or object hit counts as a request and promotes the item to RAM when it reaches that count.
Counts are halved when the counter table gets large, so old popularity fades.

Exactness
─────────
The key is a hash of the exact features array (shape, dtype, bytes) plus the model identity (size, device,
precision, CTranslate2 version) and CACHE_VERSION. Values are stored in the dtype the encoder produced (no float16
down-cast), so a hit gives the decoder bit-identical input and the transcript cannot change. That is why this is a
machine setting (ENCODER_CACHE), not part of a run's config hash. Runs record what the cache did
(profile.decoder.encoder_cache), so a benchmark can always tell which runs reused encoder work.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np

log = logging.getLogger("encoder_cache")

CACHE_VERSION = 1
TIERS = ("ram", "disk", "object")


def feature_key(features: np.ndarray, model_id: str) -> str:
    h = hashlib.blake2b(digest_size=20)
    arr = np.ascontiguousarray(features)
    h.update(f"v{CACHE_VERSION}|{model_id}|{arr.dtype.str}|{arr.shape}|".encode())
    h.update(arr.tobytes())
    return h.hexdigest()


class TieredCache:
    def __init__(self, ram_bytes: int = 256 << 20, disk_dir: str | None = None, disk_bytes: int = 4 << 30,
                 object_storage=None, admit_after: int = 2, max_counted: int = 200_000):
        self.ram_bytes, self.disk_bytes = ram_bytes, disk_bytes
        self.disk = Path(disk_dir) if disk_dir else None
        self.obj = object_storage
        self.admit_after, self.max_counted = max(1, admit_after), max_counted
        self._ram: OrderedDict[str, np.ndarray] = OrderedDict()
        self._ram_used = 0
        self._disk_used: int | None = None  # computed lazily from the directory
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()
        self.stats = {t: {"hits": 0, "read_s": 0.0, "evictions": 0, "writes": 0} for t in TIERS}
        self.stats["miss"] = {"count": 0}
        if self.disk:
            self.disk.mkdir(parents=True, exist_ok=True)

    # ── public ───────────────────────────────────────────────────────────────
    def get(self, key: str) -> tuple[np.ndarray | None, str]:
        """(value, tier) or (None, "miss"). Counts the request; promotes to RAM when frequent enough."""
        with self._lock:
            count = self._count(key)
            arr = self._ram.get(key)
            if arr is not None:
                self._ram.move_to_end(key)
                self.stats["ram"]["hits"] += 1
                return arr, "ram"
        for tier, reader in (("disk", self._disk_read), ("object", self._object_read)):
            t = time.perf_counter()
            arr = reader(key)
            if arr is not None:
                with self._lock:
                    self.stats[tier]["hits"] += 1
                    self.stats[tier]["read_s"] += time.perf_counter() - t
                if tier == "object":
                    self._disk_write(key, arr)  # bring it closer for the next time
                if count >= self.admit_after:
                    self._ram_put(key, arr)
                return arr, tier
        with self._lock:
            self.stats["miss"]["count"] += 1
        return None, "miss"

    def put(self, key: str, arr: np.ndarray) -> None:
        """Store a freshly computed value: disk (and object) always, RAM if the key is already frequent."""
        self._disk_write(key, arr)
        self._object_write(key, arr)
        with self._lock:
            frequent = self._counts.get(key, 0) >= self.admit_after
        if frequent:
            self._ram_put(key, arr)

    def summary(self) -> dict:
        with self._lock:
            return {"ram_items": len(self._ram), "ram_mb": round(self._ram_used / 2**20, 1),
                    "disk_mb": None if self._disk_used is None else round(self._disk_used / 2**20, 1),
                    **{t: dict(v) for t, v in self.stats.items()}}

    # ── frequency ────────────────────────────────────────────────────────────
    def _count(self, key: str) -> int:
        c = self._counts.get(key, 0) + 1
        self._counts[key] = c
        if len(self._counts) > self.max_counted:  # age: halve every count, forget the ones that reach 0
            self._counts = {k: v // 2 for k, v in self._counts.items() if v // 2}
        return c

    # ── RAM ──────────────────────────────────────────────────────────────────
    def _ram_put(self, key: str, arr: np.ndarray) -> None:
        if self.ram_bytes <= 0 or arr.nbytes > self.ram_bytes:
            return
        with self._lock:
            if key in self._ram:
                self._ram.move_to_end(key)
                return
            self._ram[key] = arr
            self._ram_used += arr.nbytes
            self.stats["ram"]["writes"] += 1
            while self._ram_used > self.ram_bytes:
                _, old = self._ram.popitem(last=False)
                self._ram_used -= old.nbytes
                self.stats["ram"]["evictions"] += 1

    # ── disk ─────────────────────────────────────────────────────────────────
    def _path(self, key: str) -> Path:
        return self.disk / key[:2] / f"{key}.npy"

    def _disk_read(self, key: str) -> np.ndarray | None:
        if not self.disk:
            return None
        p = self._path(key)
        try:
            arr = np.load(p, allow_pickle=False)
            os.utime(p)  # "recently used" for eviction
            return arr
        except (FileNotFoundError, ValueError, OSError):
            return None

    def _disk_write(self, key: str, arr: np.ndarray) -> None:
        if not self.disk or self.disk_bytes <= 0:
            return
        p = self._path(key)
        if p.exists():
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            np.save(f, arr, allow_pickle=False)
        os.replace(tmp, p)  # atomic: a reader never sees half a file
        size = p.stat().st_size
        with self._lock:
            if self._disk_used is None:
                self._disk_used = sum(q.stat().st_size for q in self.disk.rglob("*.npy"))
            else:
                self._disk_used += size
            self.stats["disk"]["writes"] += 1
            over = self._disk_used > self.disk_bytes
        if over:
            self._disk_evict()

    def _disk_evict(self) -> None:
        files = sorted(((q.stat().st_mtime, q.stat().st_size, q) for q in self.disk.rglob("*.npy")))
        target = int(self.disk_bytes * 0.9)
        used = sum(s for _, s, _ in files)
        for _, size, q in files:
            if used <= target:
                break
            try:
                q.unlink()
                used -= size
                self.stats["disk"]["evictions"] += 1
            except OSError:
                pass
        with self._lock:
            self._disk_used = used

    # ── object storage ───────────────────────────────────────────────────────
    def _okey(self, key: str) -> str:
        return f"encoder/{key[:2]}/{key}.npy"

    def _object_read(self, key: str) -> np.ndarray | None:
        if self.obj is None:
            return None
        try:
            if not self.obj.exists(self._okey(key)):
                return None
            with self.obj.get_audio(self._okey(key)) as f:
                return np.load(io.BytesIO(f.read()), allow_pickle=False)
        except Exception:  # noqa: BLE001  an unreachable object store is a miss, never an error
            return None

    def _object_write(self, key: str, arr: np.ndarray) -> None:
        if self.obj is None:
            return
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        buf.seek(0)
        try:
            self.obj.save_audio(self._okey(key), buf)
            with self._lock:
                self.stats["object"]["writes"] += 1
        except Exception:  # noqa: BLE001  BlobExistsError (another worker wrote it) or a store outage
            pass


# ── the process-wide cache the model wrapper uses ────────────────────────────────
_cache: TieredCache | None = None
_keepalive: deque = deque(maxlen=32)  # StorageViews made from numpy arrays borrow their memory


def configure(cache: TieredCache | None) -> None:
    global _cache
    _cache = cache


def active() -> TieredCache | None:
    return _cache


def from_settings(settings, storage=None) -> TieredCache | None:
    if not getattr(settings, "encoder_cache", False):
        return None
    return TieredCache(ram_bytes=int(settings.encoder_cache_ram_mb) << 20, disk_dir=settings.encoder_cache_dir,
                       disk_bytes=int(settings.encoder_cache_disk_mb) << 20,
                       object_storage=storage if settings.encoder_cache_object else None,
                       admit_after=settings.encoder_cache_admit_after)


def to_numpy(output) -> np.ndarray:
    """CTranslate2 StorageView (CPU or GPU) or array -> numpy array, same dtype."""
    if isinstance(output, np.ndarray):
        return output
    if getattr(output, "device", "cpu") != "cpu":
        import ctranslate2
        output = output.to_device(ctranslate2.Device.cpu)
    return np.array(output)


def to_storage(arr: np.ndarray):
    """numpy -> CTranslate2 StorageView on CPU (the decoder accepts CPU encoder output on any device, as
    faster-whisper itself does for multi-GPU). The array is kept alive while the view may be in use."""
    import ctranslate2
    arr = np.ascontiguousarray(arr)
    _keepalive.append(arr)
    return ctranslate2.StorageView.from_array(arr)
