"""Replay three access patterns against the encoder-output cache (Part J, step 2).

Runs in one process, with the real model and the real preparation, under three cache setups:
  off        no cache: every window is encoded (the baseline)
  disk       disk level only (RAM budget 0)
  ram+disk   RAM level (--ram-mb) in front of disk

and three workloads:
  A  new audio: each file once                                 -> the cache can only cost (it stores, never hits)
  B  sweep: each file under 3 decoding configs                 -> configs 2 and 3 reuse config 1's encoder output
     (beam 5, beam 1, condition_on_previous_text off; all en + packing)
  C  popular: --requests draws from a Zipf(--zipf) over files  -> a few files asked for often, a small RAM level

Every setup starts with an empty cache directory, so setups do not help each other. Each request's transcript
is compared with the 'off' transcript of the same (file, config): a cache hit must not change a single word.

    python -m scripts.replay_cache --model faster-whisper-tiny --limit 100
    python -m scripts.replay_cache --model faster-whisper-base --limit 100 --workloads B,C --ram-mb 64

Saves results/CPU/encoder_cache_replay_<model>_<ts>.json (results/GPU on cuda).
"""
import argparse
import json
import random
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select

from app.config import get_settings
from app.db.models import Audio, Dataset
from app.db.session import make_engine, make_session_factory
from app.observability.tracing import Trace, activate, self_times
from app.pipeline import encoder_cache
from app.pipeline.encoder_cache import TieredCache
from app.pipeline.prepare import AudioPreparer
from app.pipeline.registry import ModelRegistry
from app.pipeline.run_config import RunConfig
from app.storage.factory import get_storage

BASE = {"chunking": {"pack_segments": True}, "decoding": {"language": "en"}}
CONFIGS = {
    "beam5": {**BASE, "decoding": {"language": "en", "beam_size": 5}},
    "beam1": {**BASE, "decoding": {"language": "en", "beam_size": 1}},
    "cond_off": {**BASE, "decoding": {"language": "en", "beam_size": 5},
                 "model_options": {"condition_on_previous_text": False}},
}
ENCODER_STAGES = ("model.encode", "cache.encoder", "cache.encoder.store")


def workload(name: str, files: list, n_requests: int, zipf_s: float, seed: int) -> list[tuple]:
    if name == "A":
        return [(f, "beam5") for f in files]
    if name == "B":
        return [(f, c) for f in files for c in CONFIGS]
    if name == "C":
        rng = random.Random(seed)
        weights = [1 / (i + 1) ** zipf_s for i in range(len(files))]
        return [(f, "beam5") for f in rng.choices(files, weights=weights, k=n_requests)]
    raise SystemExit(f"unknown workload {name!r}")


def _dist(v: list[float]) -> dict:
    v = sorted(v)
    return {"mean": round(statistics.fmean(v), 2), "p50": round(v[len(v) // 2], 2),
            "p95": round(v[min(len(v) - 1, int(0.95 * len(v)))], 2), "sum": round(sum(v), 1)} if v else {}


def replay(wrapper, preparer, requests, cache, reference: dict | None) -> dict:
    encoder_cache.configure(cache)
    wall, enc, mismatches, texts = [], [], [], {}
    try:
        for (audio_id, key, checksum), cname in requests:
            cfg = RunConfig.model_validate(CONFIGS[cname])
            trace = Trace(f"replay:{audio_id}")
            t = time.perf_counter()
            with activate(trace):
                stream, prepared = preparer.prepare(key, checksum, cfg)
                try:
                    text = wrapper.transcribe(stream, cfg, prepared)
                finally:
                    stream.close()
            wall.append((time.perf_counter() - t) * 1000)
            st = self_times(trace.rows())
            enc.append(sum(st.get(s, 0.0) for s in ENCODER_STAGES))
            texts[(audio_id, cname)] = text
            if reference is not None and reference.get((audio_id, cname)) != text:
                mismatches.append({"audio_id": audio_id, "config": cname})
    finally:
        encoder_cache.configure(None)
    out = {"requests": len(requests), "wall_ms": _dist(wall), "encoder_ms": _dist(enc),
           "mismatches": len(mismatches), "mismatch_examples": mismatches[:5]}
    if cache is not None:
        out["cache"] = cache.summary()
    return out, texts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="faster-whisper-tiny")
    ap.add_argument("--dataset", default="librispeech-test-clean")
    ap.add_argument("--limit", type=int, default=100, help="files in the pool")
    ap.add_argument("--workloads", default="A,B,C")
    ap.add_argument("--ram-mb", type=int, default=64, help="RAM level budget for the ram+disk setup")
    ap.add_argument("--requests", type=int, default=300, help="workload C: number of requests")
    ap.add_argument("--zipf", type=float, default=1.1, help="workload C: Zipf exponent (higher = more skewed)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    st = get_settings()
    sf = make_session_factory(make_engine(st.database_url, st.db_pool_size, st.db_max_overflow, st.db_pool_timeout))
    with sf() as s:
        files = [tuple(r) for r in s.execute(select(Audio.id, Audio.storage_key, Audio.checksum)
                                             .join(Dataset, Dataset.id == Audio.dataset_id)
                                             .where(Dataset.name == a.dataset)
                                             .order_by(Audio.external_id, Audio.id).limit(a.limit))]
    if not files:
        raise SystemExit(f"no audio in dataset {a.dataset!r}")
    preparer = AudioPreparer(get_storage(st), vad_device=st.vad_device)
    wrapper = ModelRegistry(st).get(a.model)
    wrapper.preload()
    for f in files[:2]:  # warm the derived cache and the model, so the first setup is not charged for it
        stream, prepared = preparer.prepare(f[1], f[2], RunConfig.model_validate(BASE))
        stream.close()

    results = {"model": a.model, "dataset": a.dataset, "files": len(files), "device": st.device,
               "ram_mb": a.ram_mb, "measured_at": datetime.now(timezone.utc).isoformat(), "workloads": {}}
    for w in [x.strip().upper() for x in a.workloads.split(",") if x.strip()]:
        reqs = workload(w, files, a.requests, a.zipf, a.seed)
        print(f"\nWorkload {w}: {len(reqs)} requests over {len(set(r[0] for r in reqs))} files")
        res, ref = {}, None
        for setup in ("off", "disk", "ram+disk"):
            with tempfile.TemporaryDirectory(prefix="asr-enc-cache-") as tmp:
                cache = None if setup == "off" else TieredCache(
                    ram_bytes=0 if setup == "disk" else a.ram_mb << 20, disk_dir=tmp,
                    disk_bytes=st.encoder_cache_disk_mb << 20, admit_after=st.encoder_cache_admit_after)
                r, texts = replay(wrapper, preparer, reqs, cache, ref)
                if setup == "off":
                    ref = texts
                res[setup] = r
            c = r.get("cache", {})
            hits = {t: c.get(t, {}).get("hits", 0) for t in ("ram", "disk")} if c else {}
            print(f"  {setup:<9} wall mean {r['wall_ms']['mean']:>8.1f} ms  p95 {r['wall_ms']['p95']:>8.1f}"
                  f"  encoder {r['encoder_ms']['sum'] / 1000:>7.1f} s  hits {hits or '-'}"
                  f"  mismatches {r['mismatches']}")
        results["workloads"][w] = res
    out_dir = Path("results") / ("GPU" if st.device == "cuda" else "CPU")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = out_dir / f"encoder_cache_replay_{a.model.replace('faster-whisper-', '')}_{ts}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {path}")
