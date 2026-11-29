"""What preparing new audio costs, measured with an empty derived cache (Part J, precompute).

Every benchmark run so far found its resampled audio and VAD chunk plan already cached, so those costs never
appeared in a run's trace. This script prepares files exactly as a run would (same AudioPreparer, same spans),
but writes derived artifacts into a temporary directory, so every file is a cache miss and your real cache is
not touched. It also times loading the VAD and Whisper models in a fresh process.

    python -m scripts.measure_prepare --dataset librispeech-test-clean --limit 300
    python -m scripts.measure_prepare --limit 300 --models faster-whisper-tiny,faster-whisper-base

Output: per-stage cost (mean, p50, p95 ms per file), set against the model time of the runs named by
--compare (config hash prefixes; default: the recommended tiny and base configs), and saved as JSON in
results/CPU (or results/GPU on a cuda machine).
"""
import argparse
import json
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Iterator

from sqlalchemy import select

from app.config import get_settings
from app.db.models import Audio, Dataset, RunStatus, TranscriptionRun
from app.db.session import make_engine, make_session_factory
from app.observability.tracing import Trace, activate, self_times
from app.pipeline.audio_features import features_from_wav
from app.pipeline.precompute import parse_model_list
from app.pipeline.prepare import AudioPreparer
from app.pipeline.registry import ModelRegistry
from app.pipeline.run_config import RunConfig
from app.storage.base import BlobInfo, StorageBackend
from app.storage.factory import get_storage
from app.storage.local import LocalDiskStorage


class ScratchDerivedStorage(StorageBackend):
    """Originals from the real storage; derived artifacts (derived/...) in a scratch directory only."""

    def __init__(self, base: StorageBackend, scratch_root: str):
        self.base, self.scratch = base, LocalDiskStorage(scratch_root)

    def _for(self, key: str) -> StorageBackend:
        return self.scratch if key.startswith("derived/") else self.base

    def save_audio(self, key: str, stream: BinaryIO) -> BlobInfo:
        if not key.startswith("derived/"):
            raise PermissionError("measure_prepare never writes originals")
        return self.scratch.save_audio(key, stream)

    def get_audio(self, key: str) -> BinaryIO:
        return self._for(key).get_audio(key)

    def exists(self, key: str) -> bool:
        return self._for(key).exists(key)

    def list_keys(self, prefix: str = "") -> Iterator[str]:
        return self._for(prefix).list_keys(prefix)

    def delete(self, key: str) -> bool:
        return self.scratch.delete(key) if key.startswith("derived/") else False


def _dist(values: list[float]) -> dict:
    if not values:
        return {}
    v = sorted(values)
    return {"mean": round(statistics.fmean(v), 3), "p50": round(v[len(v) // 2], 3),
            "p95": round(v[min(len(v) - 1, int(0.95 * len(v)))], 3), "max": round(v[-1], 3)}


def model_time_ms(sf, prefixes: list[str], dataset: str) -> dict[str, dict]:
    out = {}
    with sf() as s:
        for prefix in prefixes:
            rows = s.execute(select(TranscriptionRun.model_version, TranscriptionRun.profile)
                             .join(Audio, Audio.id == TranscriptionRun.audio_id)
                             .join(Dataset, Dataset.id == Audio.dataset_id)
                             .where(TranscriptionRun.config_hash.startswith(prefix), Dataset.name == dataset,
                                    TranscriptionRun.status == RunStatus.done)).all()
            inf = [p["timings"]["inference_s"] * 1000 for _, p in rows if (p or {}).get("timings", {}).get("inference_s")]
            if inf:
                out[prefix] = {"model": rows[0][0], "runs": len(inf), "mean_ms": round(statistics.fmean(inf), 1)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="librispeech-test-clean")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--models", default="faster-whisper-tiny,faster-whisper-base",
                    help="models whose cold load time to measure (comma-separated; empty = none)")
    ap.add_argument("--compare", default="facba787,79f015ba", help="config hash prefixes to compare against")
    a = ap.parse_args()
    st = get_settings()
    sf = make_session_factory(make_engine(st.database_url, st.db_pool_size, st.db_max_overflow, st.db_pool_timeout))
    with sf() as s:
        files = list(s.execute(select(Audio.id, Audio.storage_key, Audio.checksum, Audio.duration)
                               .join(Dataset, Dataset.id == Audio.dataset_id).where(Dataset.name == a.dataset)
                               .order_by(Audio.external_id, Audio.id).limit(a.limit)))
    if not files:
        raise SystemExit(f"no audio in dataset {a.dataset!r}")
    cfg = RunConfig()  # default chunking: what the recommended configs use (packing is applied after the cache)

    with tempfile.TemporaryDirectory(prefix="asr-cold-cache-") as tmp:
        preparer = AudioPreparer(ScratchDerivedStorage(get_storage(st), tmp), vad_device=st.vad_device)
        loads = {}
        for backend in (preparer.vad_backends or {}).values():  # load VAD first, so file 1 is not inflated
            t = time.perf_counter()
            getattr(backend, "preload", lambda: None)()
            loads[f"vad:{backend.name}"] = round((time.perf_counter() - t) * 1000, 1)
        registry = ModelRegistry(st)
        for name in parse_model_list(a.models):
            t = time.perf_counter()
            registry.get(name).preload()
            loads[name] = round((time.perf_counter() - t) * 1000, 1)

        per_stage: dict[str, list[float]] = {}
        totals, features_ms, audio_s = [], [], 0.0
        for audio_id, key, checksum, duration in files:
            trace = Trace(f"measure:{audio_id}")
            t = time.perf_counter()
            with activate(trace):
                stream, prepared = preparer.prepare(key, checksum, cfg)
                stream.close()
            totals.append((time.perf_counter() - t) * 1000)
            for stage, ms in self_times(trace.rows()).items():
                per_stage.setdefault(stage, []).append(ms)
            t = time.perf_counter()
            with preparer.cache.resampled(key, checksum, prepared.sample_rate) as wav:
                features_from_wav(wav, [(c.start, c.end) for c in prepared.chunks], vad=True)
            features_ms.append((time.perf_counter() - t) * 1000)
            audio_s += duration or 0.0

    n = len(files)
    stages = {k: {**_dist(v), "files": len(v)} for k, v in sorted(per_stage.items(), key=lambda kv: -sum(kv[1]))}
    compare = model_time_ms(sf, [p.strip() for p in a.compare.split(",") if p.strip()], a.dataset)
    result = {"dataset": a.dataset, "files": n, "audio_s": round(audio_s, 1), "device": st.device,
              "vad_device": st.vad_device, "measured_at": datetime.now(timezone.utc).isoformat(),
              "prepare_ms": _dist(totals), "stages_ms": stages, "audio_features_ms": _dist(features_ms),
              "model_load_ms": loads, "model_time_ms": compare}

    print(f"\nCold-cache preparation, {n} files ({audio_s / n:.1f} s audio each on average), VAD on {st.vad_device}")
    print(f"  {'stage':<22}{'mean ms':>10}{'p50':>9}{'p95':>9}")
    for k, d in stages.items():
        if d["mean"] >= 0.05:
            print(f"  {k:<22}{d['mean']:>10.1f}{d['p50']:>9.1f}{d['p95']:>9.1f}")
    p = result["prepare_ms"]
    print(f"  {'TOTAL prepare':<22}{p['mean']:>10.1f}{p['p50']:>9.1f}{p['p95']:>9.1f}")
    f = result["audio_features_ms"]
    print(f"  {'audio features':<22}{f['mean']:>10.1f}{f['p50']:>9.1f}{f['p95']:>9.1f}   (outside the request today)")
    for name, ms in loads.items():
        print(f"  load {name:<17}{ms:>10.1f} ms (once per worker process)")
    for prefix, c in compare.items():
        share = 100 * p["mean"] / (p["mean"] + c["mean_ms"])
        print(f"  vs {c['model']} ({prefix}): model {c['mean_ms']:.0f} ms/file -> preparation would be "
              f"{share:.0f}% of a request on new audio")
    out = Path("results/GPU" if st.device == "cuda" else "results/CPU") / \
        f"precompute_cold_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"  Saved to: {out}")
