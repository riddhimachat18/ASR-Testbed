"""Build the company-vocabulary test set (Part J, step 3) from vocab/terms.csv and vocab/sentences.csv.

Synthesized speech (macOS `say`, several voices and speaking rates) is written in LibriSpeech layout, so the
existing importer loads it unchanged:

    python -m scripts.make_vocab_set --check                  # validate the CSVs, change nothing (any machine)
    python -m scripts.make_vocab_set                          # synthesize into data/vocab_set/tts (macOS)
    python -m scripts.import_librispeech --source data/vocab_set/tts --dataset-name vocab-tts

Real recordings (optional): put one file per sentence in a folder per speaker, named by sentence id, in any
format macOS can read (Voice Memos .m4a is fine), e.g. vocab/recordings/riddhima/j014.m4a. Then:

    python -m scripts.make_vocab_set --recordings vocab/recordings
    python -m scripts.import_librispeech --source data/vocab_set/real --dataset-name vocab-real

Adding sentences: append rows to vocab/sentences.csv with a new id (j/l = has terms, c = control, no terms),
kind (jargon | control) and author. Terms are found in the text automatically (case-insensitive, whole word).
Each output folder also gets manifest.jsonl: per clip the sentence, voice, rate, spoken text and terms present.
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

VOICES = ["Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa"]  # US, UK, AU, IE, IN, ZA English
RATES = [175, 205]  # words per minute


def load_terms(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["term"].strip()]


def load_sentences(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["text"].strip()]


def _pattern(term: str) -> re.Pattern:
    return re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])", re.IGNORECASE)


def terms_in(text: str, terms: list[dict]) -> list[str]:
    found = []
    for t in terms:
        found += [t["term"]] * len(_pattern(t["term"]).findall(text))
    return found


def spoken(text: str, terms: list[dict]) -> str:
    for t in terms:
        if t.get("say_as"):
            text = _pattern(t["term"]).sub(t["say_as"], text)
    return text


def check(terms: list[dict], sentences: list[dict]) -> tuple[list[str], list[str]]:
    """(problems that stop the build, warnings). LibriSpeech terms need fewer sentences: they also occur in
    real LibriSpeech audio (143 test-clean utterances), which is scored with the same term list."""
    problems, ids, uses = [], Counter(s["id"] for s in sentences), Counter()
    problems += [f"duplicate sentence id {i}" for i, n in ids.items() if n > 1]
    for s in sentences:
        found = terms_in(s["text"], terms)
        if s["kind"] == "control" and found:
            problems.append(f"{s['id']}: control sentence contains {found}")
        if s["kind"] == "jargon" and not found:
            problems.append(f"{s['id']}: jargon sentence contains no term")
        if s["kind"] not in ("jargon", "control"):
            problems.append(f"{s['id']}: kind must be jargon or control")
        uses.update(found)
    warnings = [f"term {t['term']!r} is in only {uses[t['term']]} sentence(s)" for t in terms
                if uses[t["term"]] < (2 if t["group"] == "librispeech" else 3)]
    return problems, warnings


def installed_voices() -> set[str]:
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    return {line.split("  ")[0].strip() for line in out.splitlines() if line.strip()}


def to_flac(wav_in: Path, flac_out: Path) -> float:
    import soundfile as sf
    data, sr = sf.read(str(wav_in), dtype="int16")
    if sr != 16000:
        raise ValueError(f"{wav_in}: expected 16 kHz, got {sr}")
    sf.write(str(flac_out), data, sr, format="FLAC")
    return len(data) / sr


def write_split(root: Path, speaker: str, rows: list[tuple[str, str, Path, dict]]) -> None:
    """rows: (utt_id, reference text, 16 kHz wav, manifest record). LibriSpeech layout: root/speaker/1/."""
    d = root / speaker / "1"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{speaker}-1.trans.txt", "w") as trans, open(root / "manifest.jsonl", "a") as man:
        for utt, text, wav, rec in rows:
            rec["duration_s"] = round(to_flac(wav, d / f"{utt}.flac"), 3)
            trans.write(f"{utt} {text}\n")
            man.write(json.dumps({"utt_id": utt, **rec}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", default="vocab/terms.csv")
    ap.add_argument("--sentences", default="vocab/sentences.csv")
    ap.add_argument("--out", default="data/vocab_set")
    ap.add_argument("--voices", default=",".join(VOICES))
    ap.add_argument("--voices-per-sentence", type=int, default=2)
    ap.add_argument("--recordings", help="folder of <speaker>/<sentence id>.<ext> real recordings")
    ap.add_argument("--check", action="store_true", help="validate the CSVs and print counts only")
    a = ap.parse_args()

    terms, sentences = load_terms(Path(a.terms)), load_sentences(Path(a.sentences))
    problems, warnings = check(terms, sentences)
    by_kind = Counter(s["kind"] for s in sentences)
    n_terms = sum(len(terms_in(s["text"], terms)) for s in sentences)
    print(f"{len(terms)} terms, {len(sentences)} sentences ({dict(by_kind)}), {n_terms} term occurrences")
    for p in problems:
        print("  problem:", p)
    for w in warnings:
        print("  warning:", w)
    if a.check:
        sys.exit(1 if problems else 0)
    if problems:
        sys.exit("fix the problems above first (or run --check to see them)")
    by_id = {s["id"]: s for s in sentences}

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if a.recordings:
            root = Path(a.out) / "real"
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True)
            for spk_dir in sorted(p for p in Path(a.recordings).iterdir() if p.is_dir()):
                rows = []
                for f in sorted(spk_dir.iterdir()):
                    s = by_id.get(f.stem)
                    if s is None:
                        print(f"  skip {f}: no sentence with id {f.stem!r}")
                        continue
                    wav = tmp / f"{spk_dir.name}-{f.stem}.wav"
                    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(f), str(wav)],
                                   check=True)
                    rows.append((f"{spk_dir.name}-{f.stem}", s["text"], wav,
                                 {"sentence_id": s["id"], "kind": s["kind"], "speaker": spk_dir.name,
                                  "source": "recorded", "text": s["text"], "terms": terms_in(s["text"], terms)}))
                if rows:
                    write_split(root, spk_dir.name, rows)
                    print(f"  {spk_dir.name}: {len(rows)} recordings")
        else:
            have = installed_voices()
            voices = [v for v in a.voices.split(",") if v in have]
            missing = [v for v in a.voices.split(",") if v not in have]
            if missing:
                print(f"  voices not installed, skipped: {missing} (System Settings > Accessibility > Spoken Content)")
            if not voices:
                sys.exit("no voices available")
            root = Path(a.out) / "tts"
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True)
            per_voice: dict[str, list] = {v: [] for v in voices}
            k = min(a.voices_per_sentence, len(voices))
            for i, s in enumerate(sentences):
                for j in range(k):
                    v, rate = voices[(i * k + j) % len(voices)], RATES[(i + j) % len(RATES)]
                    say_text = spoken(s["text"], terms)
                    utt = f"{v.lower()}-{s['id']}"
                    wav = tmp / f"{utt}.wav"
                    subprocess.run(["say", "-v", v, "-r", str(rate), "--file-format=WAVE",
                                    "--data-format=LEI16@16000", "-o", str(wav), say_text], check=True)
                    per_voice[v].append((utt, s["text"], wav,
                                         {"sentence_id": s["id"], "kind": s["kind"], "speaker": v, "rate": rate,
                                          "source": "tts", "text": s["text"], "spoken": say_text,
                                          "terms": terms_in(s["text"], terms), "author": s.get("author", "")}))
            for v, rows in per_voice.items():
                if rows:
                    write_split(root, v.lower(), rows)
            print(f"  wrote {sum(len(r) for r in per_voice.values())} clips with {len(voices)} voices to {root}")
