"""Export one model + config's runs on a dataset to a portable file, keyed by utterance ID.

The CPU and GPU machines have separate databases whose audio ids differ, so results move between them as these
exports and are compared with scripts/compare_runs.py, matched on audio.external_id (the LibriSpeech utterance ID).

    python -m scripts.export_runs --model faster-whisper-tiny --machine mac-cpu            # the only execution
    python -m scripts.export_runs --model faster-whisper-tiny --config-hash 3fa1 \
        --execution-key 9ab2 --machine rtx3050

A method hash can cover several executions: the same whisper.cpp method on a phone and on a laptop. They are
different run sets and are never mixed into one export; pass --execution-key when more than one exists.

Writes results/exports/<machine>_<model>_<hash8>_<normalization>.jsonl.gz (one JSON line per file) and a
.meta.json beside it (config, execution, summary, git commit). Exports are small (~1-2 MB) and are committed.
Export BEFORE re-scoring with another normalization: re-scoring overwrites the stored scores.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import select

from app.config import get_settings
from app.db.models import Audio, Dataset, ReferenceTranscript, RunStatus, TranscriptionRun
from app.db.session import make_engine, make_session_factory
from app.evaluation.summary import git_commit, summarize
from app.pipeline.execution import (attach_execution_key, canonical_execution, execution_from_meta,
                                    execution_key_from_profile, execution_summary_from_profile)
from app.pipeline.export import EXPORT_FORMAT, summary_rows, write_export

_STATUS_RANK = {RunStatus.done: 2, RunStatus.failed: 1}


def config_hashes(s, dataset_id: str, model: str) -> dict[str | None, int]:
    rows = s.execute(select(TranscriptionRun.config_hash, TranscriptionRun.id)
                     .join(Audio, Audio.id == TranscriptionRun.audio_id)
                     .where(Audio.dataset_id == dataset_id, TranscriptionRun.model_version == model)).all()
    out: dict[str | None, int] = {}
    for h, _ in rows:
        out[h] = out.get(h, 0) + 1
    return out


def execution_options(s, dataset_id: str, model: str, cfg_hash: str) -> dict[str | None, dict]:
    """Executions present under one method hash: the phone and the laptop are separate run sets."""
    q = (select(TranscriptionRun)
         .join(Audio, Audio.id == TranscriptionRun.audio_id)
         .where(Audio.dataset_id == dataset_id, TranscriptionRun.model_version == model,
                TranscriptionRun.config_hash == cfg_hash))
    out: dict[str | None, dict] = {}
    for run in s.scalars(q):
        key = execution_key_from_profile(run.profile)
        item = out.setdefault(key, {"runs": 0, "summary": execution_summary_from_profile(run.profile)})
        item["runs"] += 1
    return out


def collect(s, dataset_id: str, model: str, cfg_hash: str,
            execution_key: str | None = None) -> tuple[list[dict], dict]:
    """One row per audio file (its latest done run, else its latest failed run) and the config."""
    q = (select(TranscriptionRun, Audio, ReferenceTranscript.text)
         .join(Audio, Audio.id == TranscriptionRun.audio_id)
         .outerjoin(ReferenceTranscript, ReferenceTranscript.audio_id == Audio.id)
         .where(Audio.dataset_id == dataset_id, TranscriptionRun.model_version == model,
                TranscriptionRun.config_hash == cfg_hash,
                TranscriptionRun.status.in_([RunStatus.done, RunStatus.failed])))
    best: dict[str, tuple] = {}
    for run, audio, ref in s.execute(q):
        key = execution_key_from_profile(run.profile)
        if execution_key is not None and key != execution_key:
            continue
        order = (_STATUS_RANK[run.status], run.created_at)
        if audio.id not in best or order > best[audio.id][0]:
            best[audio.id] = (order, run, audio, ref)
    rows, config = [], None
    for _, run, audio, ref in best.values():
        config = run.config
        m = run.metrics or {}
        rows.append({
            "utt_id": audio.external_id, "audio_checksum": audio.checksum, "duration_s": audio.duration,
            "reference": ref, "transcript": run.transcript, "status": run.status.value, "error": run.error,
            "wer": run.wer, "cer": run.cer, "normalization": m.get("normalization"),
            **{k: m.get(k) for k in ("ref_words", "word_substitutions", "word_deletions", "word_insertions",
                                     "ref_chars", "char_substitutions", "char_deletions", "char_insertions")},
            "latency_s": run.latency, "profile": run.profile, "started_at": run.started_at.isoformat()
            if run.started_at else None, "run_id": run.id, "config_hash": run.config_hash,
            "execution_key": execution_key_from_profile(run.profile),
        })
    rows.sort(key=lambda r: r["utt_id"] or "")
    return rows, config


def _select_execution(options: dict[str | None, dict], wanted: str | None) -> str | None:
    if wanted:
        matches = [key for key in options if key and key.startswith(wanted)]
        if len(matches) == 1:
            return matches[0]
        listing = "\n".join(_format_execution(key, item) for key, item in options.items())
        sys.exit(f"{'no' if not matches else 'several'} execution keys match {wanted!r}. Available:\n{listing}")
    if len(options) == 1:
        return next(iter(options))
    listing = "\n".join(_format_execution(key, item) for key, item in options.items())
    sys.exit(f"several executions share this method hash; pass --execution-key. Available:\n{listing}")


def _format_execution(key: str | None, item: dict) -> str:
    s = item.get("summary") or {}
    where = " · ".join(str(v) for v in (s.get("target"), s.get("machine"), s.get("mode")) if v)
    return f"  {key or 'unknown'}  ({item['runs']} runs)  {where}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Export one execution of a model + config for comparison")
    ap.add_argument("--model", required=True)
    ap.add_argument("--machine", required=True, help="label for where the runs ran, e.g. mac-cpu or rtx3050")
    ap.add_argument("--dataset", default="librispeech-test-clean")
    ap.add_argument("--config-hash", help="full hash or a unique prefix; optional when only one exists")
    ap.add_argument("--execution-key", help="full key or a unique prefix; optional when only one execution exists")
    ap.add_argument("--worker-concurrency", type=int, help="Celery workers that ran these runs (for speed comparisons)")
    ap.add_argument("--out", help="default: results/exports/<machine>_<model>_<hash8>_<normalization>.jsonl.gz")
    ap.add_argument("--force", action="store_true", help="overwrite an existing export")
    a = ap.parse_args()

    st = get_settings()
    sf = make_session_factory(make_engine(st.database_url))
    with sf() as s:
        ds = s.scalar(select(Dataset).where(Dataset.name == a.dataset))
        if ds is None:
            sys.exit(f"dataset {a.dataset!r} not found")
        hashes = config_hashes(s, ds.id, a.model)
        matching = [h for h in hashes if h and (a.config_hash is None or h.startswith(a.config_hash))]
        if len(matching) != 1:
            listing = "\n".join(f"  {h}  ({n} runs)" for h, n in hashes.items())
            sys.exit(f"{'no' if not matching else 'several'} config hashes match for {a.model} on {a.dataset}; "
                     f"pass --config-hash. Available:\n{listing}")
        cfg_hash = matching[0]
        execution_key = _select_execution(execution_options(s, ds.id, a.model, cfg_hash), a.execution_key)
        rows, config = collect(s, ds.id, a.model, cfg_hash, execution_key)

    missing = sum(r["utt_id"] is None for r in rows)
    if missing:
        sys.exit(f"{missing} files have no external_id (utterance ID). Run alembic upgrade head, then re-run "
                 "scripts/import_librispeech.py on the same split to backfill, and export again.")
    norms = {r["normalization"] for r in rows if r["wer"] is not None}
    if len(norms) > 1:
        sys.exit(f"runs are scored under several normalizations {sorted(map(str, norms))}; re-score first")
    normalization = next(iter(norms), None) or "unscored"

    execution = attach_execution_key(canonical_execution(execution_from_meta(None, rows)))
    out = Path(a.out or f"results/exports/{a.machine}_{a.model}_{cfg_hash[:8]}_{normalization}.jsonl.gz")
    meta = {"format": EXPORT_FORMAT, "model": a.model, "dataset": a.dataset, "machine": a.machine,
            "config_hash": cfg_hash, "config": config, "normalization": normalization,
            "execution": execution, "execution_key": execution_key or execution.get("key"),
            "worker_concurrency": a.worker_concurrency,
            "exported_at": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
            "files": len(rows), "summary": summarize(summary_rows(rows))}
    try:
        meta_path = write_export(rows, meta, out, a.force)
    except FileExistsError as e:
        raise SystemExit(str(e)) from e
    w = meta["summary"].get("wer", {}).get("micro")
    print(f"exported {len(rows)} files ({meta['summary']['runs_done']} done, WER {w}) to {out}\nmeta: {meta_path}")


if __name__ == "__main__":
    main()
