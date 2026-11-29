"""Which reference words does a model get wrong most often? (Part J, step 3: choosing vocabulary terms.)

Reads exported runs (results/exports/*.jsonl.gz), normalizes reference and transcript with the export's
normalization, aligns them word by word, and counts for every reference word how often it was spoken and how
often it was substituted or deleted, and what it became.

    python -m scripts.hard_terms results/exports/mac-cpu_faster-whisper-tiny_facba787_whisper-en-v1.jsonl.gz \
        results/exports/mac-cpu_faster-whisper-base_79f015ba_whisper-en-v1.jsonl.gz --top 80 --json out.json
"""
import argparse
import gzip
import json
from collections import Counter, defaultdict

import jiwer

from app.evaluation.metrics import normalize_text


def word_errors(path: str) -> tuple[Counter, Counter, dict]:
    seen, wrong, became = Counter(), Counter(), defaultdict(Counter)
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") != "done" or not r.get("reference"):
                continue
            norm = r.get("normalization") or "whisper-en-v1"
            ref, hyp = normalize_text(r["reference"], norm), normalize_text(r.get("transcript") or "", norm)
            if not ref:
                continue
            out = jiwer.process_words(ref, hyp or "<empty>")
            rw, hw = out.references[0], out.hypotheses[0]
            for chunk in out.alignments[0]:
                for k in range(chunk.ref_start_idx, chunk.ref_end_idx):
                    w = rw[k]
                    seen[w] += 1
                    if chunk.type == "substitute":
                        wrong[w] += 1
                        became[w][hw[chunk.hyp_start_idx + k - chunk.ref_start_idx]] += 1
                    elif chunk.type == "delete":
                        wrong[w] += 1
                        became[w]["<deleted>"] += 1
    return seen, wrong, became


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exports", nargs="+")
    ap.add_argument("--min-seen", type=int, default=2, help="per export")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--json")
    a = ap.parse_args()
    per = {}
    for p in a.exports:
        per[p] = word_errors(p)
    words = set().union(*(s.keys() for s, _, _ in per.values()))
    rows = []
    for w in words:
        stats = [(s[w], e[w]) for s, e, _ in per.values()]
        if min(n for n, _ in stats) < a.min_seen:
            continue
        rate = [e / n for n, e in stats]
        bec = Counter()
        for _, _, b in per.values():
            bec.update(b[w])
        rows.append({"word": w, "seen": [n for n, _ in stats], "wrong": [e for _, e in stats],
                     "miss_rate": [round(x, 2) for x in rate], "became": bec.most_common(3)})
    rows.sort(key=lambda r: (-min(r["miss_rate"]), -sum(r["wrong"])))
    print(f"{'word':<16}{'seen':>10}{'miss rate':>16}  became")
    for r in rows[:a.top]:
        print(f"{r['word']:<16}{'/'.join(map(str, r['seen'])):>10}{'/'.join(f'{x:.2f}' for x in r['miss_rate']):>16}  "
              + ", ".join(f"{b} ×{n}" for b, n in r["became"]))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
