"""Backfill a portable export into this machine's run table.

An export is a projection of `TranscriptionRun` rows, so importing one is not a separate data path: it calls the
same persistence function a host/Android batch executor calls. Use it to bring the committed 200-file Android
export into a database that already has the dataset's audio and references (no phone rerun).

    python -m scripts.import_export \
        results/exports/android-sm-m346b_random200_whisper-cpp-tiny_a91bc1c7_whisper-en-v1.jsonl.gz
    python -m scripts.import_export --dataset librispeech-test-clean --dry-run <export>

Rows are idempotent on (audio, model, config hash, execution key), so running it twice is safe. It refuses rows
whose `utt_id` has no Audio row: import the dataset first (scripts/import_librispeech.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_settings
from app.db.session import make_engine, make_session_factory
from app.pipeline.execution import execution_from_meta, execution_key, execution_summary
from app.pipeline.export import load_export
from app.pipeline.result_store import persist_export


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill an export into transcription_runs")
    ap.add_argument("export", type=Path)
    ap.add_argument("--dataset", help="override the export's dataset name")
    ap.add_argument("--replace", action="store_true", help="update a matching run instead of skipping it")
    ap.add_argument("--dry-run", action="store_true", help="read and describe the export without writing")
    a = ap.parse_args()

    meta, rows = load_export(a.export)
    execution = execution_from_meta(meta, rows)
    summary = execution_summary(execution)
    dataset = a.dataset or meta.get("dataset")
    print(f"export: {a.export}")
    print(f"dataset: {dataset} · model: {meta.get('model_version') or meta.get('model')} · "
          f"method: {str(meta.get('config_hash'))[:12]} · files: {len(rows)}")
    if summary:
        print(f"execution: {summary.get('key', '')[:12]} · {summary.get('target')} · {summary.get('machine')} · "
              f"{summary.get('mode')} · {summary.get('device')}")
    if a.dry_run:
        print("dry run: no database writes")
        return

    st = get_settings()
    sf = make_session_factory(make_engine(st.database_url))
    try:
        counts = persist_export(sf, a.export, dataset=a.dataset, replace=a.replace)
    except ValueError as e:
        sys.exit(str(e))
    print(f"database: {counts['inserted']} inserted, {counts['updated']} updated, "
          f"{counts['skipped']} already present, {counts['missing_audio']} missing audio")
    if counts["missing_audio"]:
        examples = ", ".join(counts.get("missing_examples") or [])
        sys.exit(f"{counts['missing_audio']} rows had no Audio row in {dataset!r} ({examples}); "
                 "import the dataset first (scripts/import_librispeech.py)")
    print(f"execution key: {execution_key(execution)}")


if __name__ == "__main__":
    main()
