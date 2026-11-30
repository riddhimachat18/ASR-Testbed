"""Score how well two exports get the company terms right (Part J, step 3). B minus A, paired by utterance.

    python -m scripts.score_terms results/exports/mac-cpu_faster-whisper-tiny_<A>_whisper-en-v1.jsonl.gz \\
        results/exports/mac-cpu_faster-whisper-tiny_<B>_whisper-en-v1.jsonl.gz --terms vocab/terms.csv

Per clip, a term is counted in the reference and in the transcript, both normalized as the export was. A
spoken term counts as recognized up to the number of times it was spoken (min(ref, hyp)); any extra in the
transcript is a false insertion. Acronyms and codes also match with their letters spaced ("p t w", "rx 40").

Reported for A and B, with a paired bootstrap 95% interval for B - A (10,000 resamples of clips):
  term recall         recognized / spoken, overall and per group and pattern of terms.csv
  false insertions    terms written but not spoken, per 100 clips; and on control clips (no terms spoken)
  WER                 on clips with terms, and on clips without any (does the vocabulary hurt ordinary speech?)
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.evaluation.metrics import normalize_text
from scripts.compare_runs import load, paired_bootstrap


def term_patterns(term: str, norm: str) -> list[re.Pattern]:
    forms = {normalize_text(term, norm)}
    compact = re.sub(r"[^A-Za-z0-9]", "", term)
    if compact.upper() == compact and any(c.isalpha() for c in compact):  # acronym or code: LOTO, RX-40
        forms.add(" ".join(compact.lower()))
        forms.add(" ".join(re.findall(r"[a-z]+|\d+", compact.lower())))
        forms.add(compact.lower())
    return [re.compile(rf"(?<!\S){re.escape(f)}(?!\S)") for f in sorted(forms, key=len, reverse=True) if f]


def count(text: str, pats: list[re.Pattern]) -> int:
    n = 0
    for p in pats:  # longest form first; blank out matches so a shorter form cannot count them again
        text, k = p.subn(" \0 ", text)
        n += k
    return n


def clip_counts(rows: dict, terms: list[dict], norm: str) -> dict:
    pats = {t["term"]: term_patterns(t["term"], norm) for t in terms}
    out = {}
    for utt, r in rows.items():
        if r.get("status") != "done" or not r.get("reference"):
            continue
        ref, hyp = normalize_text(r["reference"], norm), normalize_text(r.get("transcript") or "", norm)
        per = {}
        for t in terms:
            rc, hc = count(ref, pats[t["term"]]), count(hyp, pats[t["term"]])
            if rc or hc:
                per[t["term"]] = (rc, hc)
        errs = sum(r.get(k) or 0 for k in ("word_substitutions", "word_deletions", "word_insertions"))
        out[utt] = {"terms": per, "ref_words": r.get("ref_words") or 0, "errors": errs}
    return out


def _ci(ref, ea, eb, iters):
    if ref.sum() == 0:
        return None
    b = paired_bootstrap(ref.astype(float), ea.astype(float), eb.astype(float), iters=iters)
    return {"ci95": [round(x, 4) for x in b["ci95"]], "p": round(b["p"], 4)}


def score(ca: dict, cb: dict, terms: list[dict], iters: int) -> dict:
    common = sorted(set(ca) & set(cb))
    info = {t["term"]: t for t in terms}
    res = {"clips": len(common)}

    def recall(select):
        spoken = np.array([sum(rc for t, (rc, _) in ca[u]["terms"].items() if select(t)) for u in common])
        miss = {}
        for side, c in (("a", ca), ("b", cb)):
            miss[side] = np.array([sum(rc - min(rc, hc) for t, (rc, hc) in c[u]["terms"].items() if select(t))
                                   for u in common])
        n = int(spoken.sum())
        if not n:
            return None
        ra, rb = 1 - miss["a"].sum() / n, 1 - miss["b"].sum() / n
        ci = _ci(spoken, miss["a"], miss["b"], iters)  # CI of miss-rate change; recall change is its negative
        return {"spoken": n, "a": round(ra, 4), "b": round(rb, 4), "b_minus_a": round(rb - ra, 4),
                "ci95": [round(-ci["ci95"][1], 4), round(-ci["ci95"][0], 4)], "p": ci["p"]}

    res["recall"] = {"all": recall(lambda t: True)}
    for key in ("group", "pattern"):
        for v in sorted({t.get(key, "") for t in terms}):
            r = recall(lambda t, v=v, key=key: info[t].get(key, "") == v)
            if r:
                res["recall"][f"{key}: {v}"] = r
    res["per_term"] = {t["term"]: recall(lambda x, t=t["term"]: x == t) for t in terms}
    res["per_term"] = {k: v for k, v in res["per_term"].items() if v}

    def inserted(c, u):
        return sum(max(0, hc - rc) for rc, hc in c[u]["terms"].values())
    ones = np.ones(len(common))
    ia, ib = np.array([inserted(ca, u) for u in common]), np.array([inserted(cb, u) for u in common])
    res["false_insertions_per_100_clips"] = {"a": round(100 * ia.mean(), 2), "b": round(100 * ib.mean(), 2),
                                             **(_ci(ones, ia, ib, iters) or {})}
    control = [i for i, u in enumerate(common) if not any(rc for rc, _ in ca[u]["terms"].values())]
    res["control_clips_with_a_false_term"] = {"clips": len(control),
                                              "a": int((ia[control] > 0).sum()), "b": int((ib[control] > 0).sum())}

    for label, idx in (("wer_clips_with_terms", [i for i in range(len(common)) if i not in set(control)]),
                       ("wer_clips_without_terms", control)):
        if not idx:
            continue
        ref = np.array([ca[common[i]]["ref_words"] for i in idx], float)
        ea = np.array([ca[common[i]]["errors"] for i in idx], float)
        eb = np.array([cb[common[i]]["errors"] for i in idx], float)
        res[label] = {"clips": len(idx), "a": round(ea.sum() / ref.sum(), 4), "b": round(eb.sum() / ref.sum(), 4),
                      **(_ci(ref, ea, eb, iters) or {})}
    return res


def render(res: dict, la: str, lb: str) -> str:
    pct = lambda x: f"{100 * x:.1f}%"
    lines = [f"A = {la}", f"B = {lb}", f"{res['clips']} paired clips", "",
             f"{'term recall':<34}{'spoken':>8}{'A':>9}{'B':>9}{'B - A':>9}   95% CI          p"]
    for k, r in res["recall"].items():
        lines.append(f"  {k:<32}{r['spoken']:>8}{pct(r['a']):>9}{pct(r['b']):>9}{100 * r['b_minus_a']:>+8.1f}"
                     f"   [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}]  {r['p']:.4f}")
    fi = res["false_insertions_per_100_clips"]
    cc = res["control_clips_with_a_false_term"]
    lines += ["", f"false term insertions per 100 clips: A {fi['a']}  B {fi['b']}",
              f"control clips with a term nobody said: A {cc['a']}/{cc['clips']}  B {cc['b']}/{cc['clips']}"]
    for k in ("wer_clips_with_terms", "wer_clips_without_terms"):
        if k in res:
            w = res[k]
            ci = f"  95% CI [{100 * w['ci95'][0]:+.2f}, {100 * w['ci95'][1]:+.2f}] pts  p {w['p']}" if "ci95" in w else ""
            lines.append(f"{k.replace('_', ' ')} ({w['clips']}): A {pct(w['a'])}  B {pct(w['b'])}{ci}")
    worst = sorted(res["per_term"].items(), key=lambda kv: kv[1]["b"])[:10]
    lines += ["", "lowest recall with B: " + ", ".join(f"{t} {pct(r['b'])} (A {pct(r['a'])})" for t, r in worst)]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--terms", default="vocab/terms.csv")
    ap.add_argument("--iters", type=int, default=10_000)
    ap.add_argument("--json", help="also write the full result here")
    a = ap.parse_args()
    with open(a.terms, newline="") as f:
        terms = [r for r in csv.DictReader(f) if r["term"].strip()]
    ma, ra = load(a.a)
    mb, rb = load(a.b)
    norm = ma.get("normalization") or "whisper-en-v1"
    if (mb.get("normalization") or norm) != norm:
        raise SystemExit("the two exports use different normalizations")
    res = score(clip_counts(ra, terms, norm), clip_counts(rb, terms, norm), terms, a.iters)
    print(render(res, f"{ma.get('model')} {str(ma.get('config_hash'))[:8]}", f"{mb.get('model')} {str(mb.get('config_hash'))[:8]}"))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"a": a.a, "b": a.b, **res}, indent=1))
