"""Persist a run set into the same `transcription_runs` table regardless of execution target.

The server worker writes runs one at a time; a host/Android batch executor returns many results from one
process. Both end here, so "database ingestion" is not an Android feature: it is the persistence leg of the
shared run lifecycle. Warm batch execution stays one process; this function only writes its results.
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Audio, Dataset, RunStatus, TranscriptionRun
from app.pipeline.execution import (attach_execution_key, canonical_execution, execution_from_meta,
                                    execution_key_from_profile)
from app.pipeline.export import METRIC_FIELDS


def _started_at(value) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _execution_for(row: dict, execution: dict | None) -> tuple[dict, str | None]:
    profile = row.get("profile") or {}
    # The caller's description is the full one; a row's profile.execution is the canonical copy.
    source = execution or profile.get("execution") or profile.get("runtime")
    spec = attach_execution_key(canonical_execution(source))
    key = spec.get("key") or row.get("execution_key") or execution_key_from_profile(profile)
    if key and not spec.get("key"):
        spec["key"] = key
    return spec, key


def _profile(row: dict, execution: dict, key: str | None, batch: dict | None) -> dict:
    profile = dict(row.get("profile") or {})
    profile["execution"] = execution
    if key:
        runtime = dict(profile.get("runtime") or {})
        runtime["execution_key"] = key
        profile["runtime"] = runtime
    if batch:
        profile["batch"] = batch
    return profile


def _metrics(row: dict, normalization: str | None) -> dict | None:
    if row.get("wer") is None:
        return None
    metrics = {k: row.get(k) for k in METRIC_FIELDS}
    metrics["normalization"] = row.get("normalization") or normalization
    return metrics


def persist_export(session_factory: sessionmaker[Session], path, *, dataset: str | None = None,
                   replace: bool = False) -> dict:
    """Backfill one portable export through the same persistence function as a live executor.

    Historical files are evidence, not a second store: this only reads the export contract and writes the same
    `TranscriptionRun` rows a host/Android batch would have written.
    """
    from app.pipeline.export import load_export

    meta, rows = load_export(path)
    dataset = dataset or meta.get("dataset")
    model_version = meta.get("model_version") or meta.get("model")
    config_hash = meta.get("config_hash")
    if not dataset or not model_version or not config_hash:
        raise ValueError("export metadata needs dataset, model/model_version and config_hash")
    return persist_results(
        session_factory, dataset=dataset, model_version=model_version,
        config=meta.get("config") or {}, config_hash=config_hash, rows=rows,
        execution=execution_from_meta(meta, rows), batch=meta.get("batch_metrics"),
        normalization=meta.get("normalization"), replace=replace,
    )


def persist_results(session_factory: sessionmaker[Session], *, dataset: str, model_version: str, config: dict,
                    config_hash: str, rows: Iterable[dict], execution: dict | None = None,
                    batch: dict | None = None, normalization: str | None = None,
                    replace: bool = False) -> dict:
    """Insert one `TranscriptionRun` per export row, idempotently.

    Identity is `(audio, model_version, config_hash, execution_key)`, so the same method on a phone and a laptop
    are different run sets, while re-importing the same export is a no-op. `replace` updates an existing matching
    run instead of skipping it.
    """
    rows = list(rows)
    counts = {"inserted": 0, "updated": 0, "skipped": 0, "missing_audio": 0, "failed": 0}
    missing: list[str] = []
    with session_factory() as s:
        ds = s.scalar(select(Dataset).where(Dataset.name == dataset))
        if ds is None:
            raise ValueError(f"dataset {dataset!r} not found; import the audio/references first")
        audio_by_utt = {a.external_id: a for a in s.scalars(
            select(Audio).where(Audio.dataset_id == ds.id, Audio.external_id.is_not(None)))}
        existing: dict[str, list[TranscriptionRun]] = {}
        for run in s.scalars(select(TranscriptionRun).where(
                TranscriptionRun.audio_id.in_([a.id for a in audio_by_utt.values()]),
                TranscriptionRun.model_version == model_version,
                TranscriptionRun.config_hash == config_hash)):
            existing.setdefault(run.audio_id, []).append(run)

        for row in rows:
            utt = row.get("utt_id")
            audio = audio_by_utt.get(utt)
            if audio is None:
                counts["missing_audio"] += 1
                if utt:
                    missing.append(str(utt))
                continue
            spec, key = _execution_for(row, execution)
            same = next((r for r in existing.get(audio.id, [])
                         if execution_key_from_profile(r.profile) == key), None)
            if row.get("run_id"):
                by_id = s.get(TranscriptionRun, row["run_id"])
                if by_id is not None:
                    counts["skipped"] += 1
                    continue
            if same is not None and not replace:
                counts["skipped"] += 1
                continue

            status_value = row.get("status") or "done"
            try:
                status = RunStatus(status_value)
            except ValueError:
                status = RunStatus.failed
            metrics = _metrics(row, normalization)
            profile = _profile(row, spec, key, batch)
            fields = {
                "config": config,
                "config_hash": config_hash,
                "status": status,
                "transcript": row.get("transcript") if status == RunStatus.done else None,
                "error": row.get("error") if status == RunStatus.failed else None,
                "wer": row.get("wer") if status == RunStatus.done else None,
                "cer": row.get("cer") if status == RunStatus.done else None,
                "metrics": metrics if status == RunStatus.done else None,
                "latency": row.get("latency_s") if status == RunStatus.done else None,
                "profile": profile,
                "started_at": _started_at(row.get("started_at")),
            }
            if same is not None:
                for name, value in fields.items():
                    setattr(same, name, value)
                counts["updated"] += 1
            else:
                run = TranscriptionRun(audio_id=audio.id, model_version=model_version, attempts=1, **fields)
                s.add(run)
                existing.setdefault(audio.id, []).append(run)
                counts["inserted"] += 1
            if status == RunStatus.failed:
                counts["failed"] += 1
        s.commit()
    if missing:
        counts["missing_examples"] = missing[:10]
    return counts
