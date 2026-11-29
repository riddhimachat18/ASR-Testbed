"""Precompute and preload (Part J): work that depends only on the audio, or on nothing at all, is done before a
transcription request arrives, so the request pays only for the model.

Design decisions
────────────────
* What can be done ahead, and when:
    model weights (and the VAD model)   when a worker process starts (preload; settings.preload_models)
    16 kHz resample, VAD, chunk plan    when the audio is imported or uploaded (Precomputer.precompute)
    audio features                      at the same time, from the same resampled audio
  Everything else (features for the model, encoder, decoder) depends on the run's settings and model, so it
  cannot be done before the request (the encoder output can be cached across requests: Part J step 2).
* Precompute writes into the same content-addressed derived cache that runs read (app/pipeline/derived.py), so a
  later run finds a cache hit and its "prepare" stage shrinks to a lookup. Nothing else needs to change in the
  run path, and a precompute that never happened only costs the run what it cost before.
* What precompute itself cost is kept per file in audio_features.extra["precompute"] (stage times in ms, which
  cache entries already existed), so the dashboard and reports can show the work moved out of the request.
* Precomputing uses the default run config's chunking unless told otherwise: the chunk plan is keyed by the
  chunking settings, so a run with different VAD settings would still build its own (pack_segments does not
  matter: packing is applied after the cache).
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.db.models import Audio
from app.db.repositories import AudioFeaturesRepo
from app.observability.logging import log_event
from app.observability.tracing import Trace, activate, span
from app.pipeline.audio_features import FEATURES_VERSION, features_from_wav
from app.pipeline.prepare import AudioPreparer, Prepared
from app.pipeline.run_config import RunConfig

log = logging.getLogger("precompute")


def ensure_audio_features(s: Session, preparer: AudioPreparer, audio_id: str, storage_key: str, checksum: str,
                          cfg: RunConfig, prepared: Prepared) -> bool:
    """Compute and store the file's audio features once (best effort). True if computed now."""
    try:
        repo = AudioFeaturesRepo(s)
        existing = repo.get(audio_id)
        if existing is not None and existing.version == FEATURES_VERSION:
            return False
        t = time.perf_counter()
        with preparer.cache.resampled(storage_key, checksum, prepared.sample_rate) as wav:
            plan = prepared.segments if prepared.segments is not None else prepared.chunks
            feats = features_from_wav(wav, [(c.start, c.end) for c in plan], vad=cfg.chunking.strategy == "vad")
        feats["extra"]["compute_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
        if existing is not None and (existing.extra or {}).get("precompute"):
            feats["extra"]["precompute"] = existing.extra["precompute"]
        repo.upsert(audio_id, feats)
        s.commit()
        return True
    except Exception:  # noqa: BLE001
        s.rollback()
        log_event(log, "audio_features.failed", level=logging.WARNING, exc_info=True, audio_id=audio_id)
        return False


class Precomputer:
    def __init__(self, session_factory, preparer: AudioPreparer):
        self.sf, self.preparer = session_factory, preparer

    def precompute(self, audio_id: str, cfg: RunConfig | None = None) -> dict | None:
        """Resample, VAD and chunk plan into the derived cache, and audio features into the database. Returns what
        it cost: {"stages_ms": {...}, "total_ms": ..., "cache_hits": {...}}; None if the audio does not exist."""
        cfg = cfg or RunConfig()
        with self.sf() as s:
            audio = s.get(Audio, audio_id)
            if audio is None:
                return None
            key, checksum = audio.storage_key, audio.checksum
            s.rollback()
        trace = Trace(f"precompute:{audio_id}")
        t0 = time.perf_counter()
        with activate(trace), span("precompute"):
            stream, prepared = self.preparer.prepare(key, checksum, cfg)
            stream.close()
            with self.sf() as s, span("audio_features"):
                ensure_audio_features(s, self.preparer, audio_id, key, checksum, cfg, prepared)
        record = {"stages_ms": {k: round(v * 1000.0, 3) for k, v in trace.summary().items()},
                  "total_ms": round((time.perf_counter() - t0) * 1000.0, 3), "cache_hits": prepared.cache_hits,
                  "n_chunks": len(prepared.chunks), "at": datetime.now(timezone.utc).isoformat()}
        with self.sf() as s:
            row = AudioFeaturesRepo(s).get(audio_id)
            if row is not None:
                row.extra = {**(row.extra or {}), "precompute": record}
                s.commit()
        log_event(log, "audio.precomputed", audio_id=audio_id, total_ms=record["total_ms"],
                  cache_hits=prepared.cache_hits)
        return record


def preload(registry, preparer: AudioPreparer, model_names: list[str], vad: bool = True) -> dict[str, float]:
    """Load models (and the VAD model) into this process now. Returns seconds per item actually loaded."""
    loaded: dict[str, float] = {}
    for name in model_names:
        t = time.perf_counter()
        try:
            if registry.get(name).preload():
                loaded[name] = round(time.perf_counter() - t, 3)
        except Exception:  # noqa: BLE001  a missing model must not stop the worker from starting
            log_event(log, "preload.failed", level=logging.WARNING, exc_info=True, model=name)
    if vad:
        for backend in (preparer.vad_backends or {}).values():
            t = time.perf_counter()
            try:
                if getattr(backend, "preload", lambda: False)():
                    loaded[f"vad:{backend.name}"] = round(time.perf_counter() - t, 3)
            except Exception:  # noqa: BLE001
                log_event(log, "preload.failed", level=logging.WARNING, exc_info=True, model=backend.name)
    if loaded:
        log_event(log, "preload.done", loaded=loaded)
    return loaded


def parse_model_list(value: str) -> list[str]:
    return [m.strip() for m in (value or "").split(",") if m.strip()]
