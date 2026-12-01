"""The export contract shared by database exports and host/Android batch executors.

An export is a portable projection of a run set: one JSON line per utterance plus a metadata file. It is not a
second store. `TranscriptionRun` rows are the system of record; this module turns them (or the batch executor's
equivalent results) into the same shape so comparisons do not depend on where the runs happened.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from app.pipeline.execution import attach_execution_key, canonical_execution, execution_key

EXPORT_FORMAT = 1
METRIC_FIELDS = ("ref_words", "word_substitutions", "word_deletions", "word_insertions",
                 "ref_chars", "char_substitutions", "char_deletions", "char_insertions")


def row_from_result(result: dict, normalization: str, config_hash: str,
                    runtime: dict | None = None, execution: dict | None = None) -> dict:
    """One export row from a batch executor result, scored with the shared normalization."""
    from app.evaluation.metrics import compute_metrics

    ref = result.get("reference")
    done = result.get("status") == "done"
    metrics = compute_metrics(ref, result.get("transcript") or "", normalization) if done and ref else None
    timings = {}
    for key in ("prepare_s", "score_s", "inference_s"):
        if result.get(key) is not None:
            timings[key] = result[key]
    row_runtime = dict(runtime or {})
    if result.get("mode"):
        row_runtime["mode"] = result["mode"]
    if result.get("peak_rss_mb") is not None:
        row_runtime["peak_rss_mb"] = result["peak_rss_mb"]
    if result.get("host_wall_s") is not None:
        row_runtime["host_wall_s"] = result["host_wall_s"]
    spec = canonical_execution(execution or row_runtime)
    key = execution_key(spec)
    if key:
        row_runtime["execution_key"] = key
    row_execution = attach_execution_key(spec)
    return {
        "utt_id": result["utt_id"], "audio_checksum": result.get("audio_checksum"),
        "duration_s": result.get("duration_s"), "reference": ref,
        "transcript": result.get("transcript") if done else None,
        "status": result.get("status", "done"), "error": result.get("error"),
        "wer": metrics["wer"] if metrics else None, "cer": metrics["cer"] if metrics else None,
        "normalization": normalization if metrics else None,
        **({k: metrics[k] for k in METRIC_FIELDS} if metrics else {}),
        "latency_s": result.get("total_s") if done else None,
        "profile": {
            "timings": timings,
            "runtime": row_runtime,
            "execution": row_execution,
            "decoder": {"segments": result.get("segments") or 0,
                        "fallback_prompt": (result.get("timings") or {}).get("fallback_prompt"),
                        "fallback_hits": (result.get("timings") or {}).get("fallback_hits"),
                        "fallback_segments": (result.get("timings") or {}).get("fallback_hits", 0)},
            "device": {"peak_rss_mb": result.get("peak_rss_mb")},
        } if done else None,
        "started_at": result.get("started_at"), "run_id": None, "config_hash": config_hash,
    }


def export_rows(results: list[dict], normalization: str, config_hash: str,
                runtime: dict | None = None, execution: dict | None = None) -> list[dict]:
    return [row_from_result(r, normalization, config_hash, runtime=runtime, execution=execution) for r in results]


def summary_rows(rows: list[dict]) -> list[dict]:
    return [{"status": r["status"], "wer": r["wer"], "latency": r["latency_s"], "profile": r["profile"],
             "started_at": r["started_at"], "duration": r["duration_s"],
             "metrics": {k: r[k] for k in (*METRIC_FIELDS, "normalization")} if r["wer"] is not None else None}
            for r in rows]


def write_export(rows: list[dict], meta: dict, out: Path, force: bool = False) -> Path:
    """Write the gzip JSONL and its metadata. FileExistsError keeps callers from clobbering evidence."""
    out = Path(out)
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; pass --force or choose another --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    meta_path = out.with_name(out.name.replace(".jsonl.gz", "") + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return meta_path


def load_export(path: str | Path) -> tuple[dict, list[dict]]:
    path = Path(path)
    meta_path = path.with_name(path.name.replace(".jsonl.gz", "").replace(".jsonl", "") + ".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return meta, rows
