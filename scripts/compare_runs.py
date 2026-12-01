"""Compare two exports (scripts/export_runs.py) file by file, with a paired bootstrap confidence interval.

    python -m scripts.compare_runs results/exports/mac-cpu_….jsonl.gz results/exports/rtx3050_….jsonl.gz
    python -m scripts.compare_runs A.jsonl.gz B.jsonl.gz --markdown results/comparisons/tiny_int8_vs_fp16.md

Files are matched on utterance ID. The difference reported is B minus A (positive = B makes more errors).
Paired bootstrap: resample the matched files with replacement (the same files for A and B), recompute both
micro-WERs each time; the 2.5th and 97.5th percentiles of the difference give the 95% interval, and the
two-sided p is twice the share of resamples on the far side of zero. If the interval contains 0, the data do
not show a difference.

The metadata `config_hash` identifies the method. If both exports have the same hash, the report says "same
method, different execution" and may compare warm-batch pipeline/RTF; otherwise it is a cross-method/runtime
comparison. Refused: different normalizations. Warned: different method hashes, datasets or reference texts,
files present in only one export, and per-run speed differences when worker concurrency is unknown or differs.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ERR = ("word_substitutions", "word_deletions", "word_insertions")


def load(path: str | Path) -> tuple[dict, dict[str, dict]]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    meta_path = path.with_name(path.name.replace(".jsonl.gz", "").replace(".jsonl", "") + ".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.setdefault("label", meta.get("machine") or path.stem)
    return meta, {r["utt_id"]: r for r in rows}


def _scored(r: dict | None) -> bool:
    return bool(r) and r.get("status") == "done" and r.get("wer") is not None and (r.get("ref_words") or 0) > 0


def paired_bootstrap(ref: np.ndarray, ea: np.ndarray, eb: np.ndarray, iters: int = 10_000,
                     seed: int = 0, chunk: int = 1_000) -> dict:
    """95% interval and two-sided p for micro-WER(B) - micro-WER(A) over paired files."""
    rng = np.random.default_rng(seed)
    n, diffs = len(ref), []
    for start in range(0, iters, chunk):
        idx = rng.integers(0, n, size=(min(chunk, iters - start), n))
        r = ref[idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):  # a resample with no reference words is skipped
            diffs.append(eb[idx].sum(axis=1) / r - ea[idx].sum(axis=1) / r)
    d = np.concatenate(diffs)
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min(float((d <= 0).mean()), float((d >= 0).mean())))
    return {"ci95": (float(lo), float(hi)), "p": p, "iters": iters}


def _same_method(meta_a: dict, meta_b: dict) -> bool:
    a, b = meta_a.get("config_hash"), meta_b.get("config_hash")
    return bool(a and b and a == b)


def _execution(meta: dict) -> dict:
    execution = meta.get("execution") or {}
    return {"target": execution.get("target"), "machine": meta.get("machine"), "mode": execution.get("mode"),
            "threads": execution.get("threads")}


def compare(meta_a: dict, rows_a: dict, meta_b: dict, rows_b: dict, iters: int = 10_000) -> dict:
    na, nb = meta_a.get("normalization"), meta_b.get("normalization")
    norm_a = na or next((r["normalization"] for r in rows_a.values() if r.get("normalization")), None)
    norm_b = nb or next((r["normalization"] for r in rows_b.values() if r.get("normalization")), None)
    if norm_a != norm_b:
        raise ValueError(f"different normalizations ({norm_a} vs {norm_b}); re-score one side first")
    warnings = []
    same_method = _same_method(meta_a, meta_b)
    if meta_a.get("config_hash") and meta_b.get("config_hash") and not same_method:
        warnings.append("different method config hashes: this is a cross-method/runtime comparison, not a "
                        "hardware-only comparison")
    elif not meta_a.get("config_hash") or not meta_b.get("config_hash"):
        warnings.append("one or both exports have no config_hash; method identity is unknown")
    if meta_a.get("dataset") != meta_b.get("dataset"):
        warnings.append(f"different datasets: {meta_a.get('dataset')} vs {meta_b.get('dataset')}")
    only_a = sorted(set(rows_a) - set(rows_b))
    only_b = sorted(set(rows_b) - set(rows_a))
    common = sorted(u for u in set(rows_a) & set(rows_b) if _scored(rows_a[u]) and _scored(rows_b[u]))
    unpaired = len(set(rows_a) & set(rows_b)) - len(common)
    if only_a or only_b:
        warnings.append(f"{len(only_a)} files only in A, {len(only_b)} only in B (left out)")
    if unpaired:
        warnings.append(f"{unpaired} shared files not scored on both sides (failed or unscored; left out)")
    ref_mismatch = [u for u in common if rows_a[u].get("reference") != rows_b[u].get("reference")]
    if ref_mismatch:
        warnings.append(f"{len(ref_mismatch)} files have different reference texts, e.g. {ref_mismatch[:3]}")
    if not common:
        raise ValueError("no files scored on both sides")

    ref = np.array([rows_a[u]["ref_words"] for u in common], dtype=np.int64)
    ea = np.array([sum(rows_a[u][k] for k in ERR) for u in common], dtype=np.int64)
    eb = np.array([sum(rows_b[u][k] for k in ERR) for u in common], dtype=np.int64)
    wa, wb = ea.sum() / ref.sum(), eb.sum() / ref.sum()
    boot = paired_bootstrap(ref, ea, eb, iters)
    per_file = sorted(((int(eb[i] - ea[i]), u) for i, u in enumerate(common)), reverse=True)
    comparison = ("same method, different execution" if same_method and
                  (_execution(meta_a) != _execution(meta_b)) else
                  "same method, same execution" if same_method else "different methods/runtimes")
    res = {
        "a": meta_a.get("label"), "b": meta_b.get("label"), "normalization": norm_a, "files": len(common),
        "same_method": same_method, "comparison": comparison,
        "config_hash_a": meta_a.get("config_hash"), "config_hash_b": meta_b.get("config_hash"),
        "execution_a": _execution(meta_a), "execution_b": _execution(meta_b),
        "ref_words": int(ref.sum()), "wer_a": float(wa), "wer_b": float(wb), "diff": float(wb - wa),
        **boot, "errors_a": {k: int(sum(rows_a[u][k] for u in common)) for k in ERR},
        "errors_b": {k: int(sum(rows_b[u][k] for u in common)) for k in ERR},
        "files_b_worse": int((eb > ea).sum()), "files_b_better": int((eb < ea).sum()),
        "most_worse_in_b": [(u, d) for d, u in per_file[:10] if d > 0],
        "most_better_in_b": [(u, d) for d, u in sorted(per_file)[:10] if d < 0],
        "warnings": warnings,
    }
    from app.evaluation.summary import PHRASE_LOOP_WORDS
    from app.pipeline.faster_whisper_wrapper import longest_repeated_phrase

    def phrase_files(rows):
        hits = [u for u in common if longest_repeated_phrase(rows[u].get("transcript") or "") >= PHRASE_LOOP_WORDS]
        return {"files": len(hits), "examples": hits[:5]}
    res["phrase_repeats"] = {"min_words": PHRASE_LOOP_WORDS, "a": phrase_files(rows_a), "b": phrase_files(rows_b)}
    from app.pipeline.faster_whisper_wrapper import stock_phrases

    def stock_files(rows):
        hits = [u for u in common if stock_phrases(rows[u].get("transcript") or "")]
        return {"files": len(hits), "examples": hits[:5]}
    res["stock_phrases"] = {"a": stock_files(rows_a), "b": stock_files(rows_b)}
    res["speed"] = _speed(meta_a, rows_a, meta_b, rows_b, common, warnings)
    return res


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _speed(meta_a, rows_a, meta_b, rows_b, common, warnings) -> dict | None:
    sa, sb = meta_a.get("speed") or {}, meta_b.get("speed") or {}
    if _same_method(meta_a, meta_b) and sa.get("scope") == sb.get("scope") == "warm-batch-aggregate":
        def batch(sp):
            return {"pipeline_s": sp.get("pipeline_s"), "rtf": sp.get("rtf"),
                    "threads": sp.get("threads"), "files": sp.get("files")}
        return {"scope": "warm-batch-aggregate", "a": batch(sa), "b": batch(sb)}
    ca, cb = meta_a.get("worker_concurrency"), meta_b.get("worker_concurrency")
    if ca is None or cb is None or ca != cb:
        warnings.append(f"worker concurrency {ca} vs {cb}: latency and RTF are not compared")
        return None

    def stats(rows):
        rtf = [r["latency_s"] / r["duration_s"] for r in (rows[u] for u in common)
               if r.get("latency_s") and r.get("duration_s")]
        inf = [r["profile"]["timings"]["inference_s"] / r["duration_s"] for r in (rows[u] for u in common)
               if (r.get("profile") or {}).get("timings", {}).get("inference_s") is not None and r.get("duration_s")]
        return {"rtf_mean": _mean(rtf), "inference_rtf_mean": _mean(inf)}
    return {"worker_concurrency": ca, "a": stats(rows_a), "b": stats(rows_b)}


def render(res: dict) -> str:
    lo, hi = res["ci95"]
    verdict = ("no difference shown (interval contains 0)" if lo <= 0 <= hi
               else ("B is worse" if res["diff"] > 0 else "B is better"))
    lines = [
        f"Comparison: {res['comparison']}.",
        f"Method hash: A `{res.get('config_hash_a') or 'unknown'}`; B `{res.get('config_hash_b') or 'unknown'}`.",
        "",
        f"| | A: {res['a']} | B: {res['b']} |", "| --- | --- | --- |",
        f"| WER ({res['normalization']}, {res['files']} paired files) | {res['wer_a']:.2%} | {res['wer_b']:.2%} |",
        *(f"| {k.replace('word_', '').capitalize()} | {res['errors_a'][k]} | {res['errors_b'][k]} |" for k in ERR),
    ]
    if res.get("phrase_repeats"):
        pr = res["phrase_repeats"]
        lines.append(f"| Files repeating a phrase of {pr['min_words']}+ words | {pr['a']['files']} | {pr['b']['files']} |")
    if res.get("stock_phrases"):
        sp = res["stock_phrases"]
        lines.append(f"| Files with a stock hallucination line | {sp['a']['files']} | {sp['b']['files']} |")
    if res.get("speed"):
        sa, sb = res["speed"]["a"], res["speed"]["b"]
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        if res["speed"].get("scope") == "warm-batch-aggregate":
            lines += [f"| Warm-batch pipeline ({sa.get('threads')} vs {sb.get('threads')} threads) | "
                      f"{fmt(sa.get('pipeline_s'))} s | {fmt(sb.get('pipeline_s'))} s |",
                      f"| Warm-batch RTF | {fmt(sa.get('rtf'))} | {fmt(sb.get('rtf'))} |"]
        else:
            lines += [f"| Mean RTF ({res['speed']['worker_concurrency']} worker) | {fmt(sa['rtf_mean'])} | "
                      f"{fmt(sb['rtf_mean'])} |",
                      f"| Mean inference-only RTF | {fmt(sa['inference_rtf_mean'])} | {fmt(sb['inference_rtf_mean'])} |"]
    lines += ["", f"B - A = {res['diff'] * 100:+.2f} points; 95% paired-bootstrap interval "
              f"[{lo * 100:+.2f}, {hi * 100:+.2f}], p = {res['p']:.3f} ({res['iters']} resamples): {verdict}.",
              f"Files where B made more errors: {res['files_b_worse']}; fewer: {res['files_b_better']}."]
    if res["most_worse_in_b"]:
        lines.append("Largest increases in B: " + ", ".join(f"{u} (+{d})" for u, d in res["most_worse_in_b"]))
    if res["most_better_in_b"]:
        lines.append("Largest decreases in B: " + ", ".join(f"{u} ({d})" for u, d in res["most_better_in_b"]))
    if res.get("phrase_repeats", {}).get("b", {}).get("examples"):
        lines.append("Phrase repeats in B: " + ", ".join(res["phrase_repeats"]["b"]["examples"]))
    if res.get("stock_phrases", {}).get("b", {}).get("examples"):
        lines.append("Stock lines in B: " + ", ".join(res["stock_phrases"]["b"]["examples"]))
    lines += [f"Warning: {w}" for w in res["warnings"]]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired comparison of two run exports")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--iters", type=int, default=10_000)
    ap.add_argument("--markdown", help="also write the table and verdict to this file")
    a = ap.parse_args()
    try:
        res = compare(*load(a.a), *load(a.b), iters=a.iters)
    except ValueError as e:
        sys.exit(str(e))
    text = render(res)
    print(text)
    if a.markdown:
        Path(a.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(a.markdown).write_text(text + "\n")


if __name__ == "__main__":
    main()
