"""Live demo: one voice note transcribed without and with the company term list, side by side.

    python -m scripts.demo_vocab --say "Apply Kwikseal to the RX-40 at the Vorstadt depot"   # macOS voice
    python -m scripts.demo_vocab --say "..." --voice Rishi
    python -m scripts.demo_vocab --file ~/Desktop/voice_note.m4a                               # a recording
    python -m scripts.demo_vocab --record 6                                                    # 6 s from the mic

Same model and settings as the frozen results (tiny, int8 on CPU, English, beam 5) unless --model is given.
Terms from vocab/terms.csv are highlighted: green = written correctly. With --say, the script also knows what
was said, so it reports how many terms each version got right.
"""
import argparse
import csv
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from app.config import get_settings
from app.pipeline.faster_whisper_wrapper import FasterWhisperWrapper, _get_model, prompt_tokens
from app.pipeline.run_config import RunConfig
from scripts.make_vocab_set import spoken

GREEN, DIM, BOLD, END = "\033[1;32m", "\033[2m", "\033[1m", "\033[0m"


def load_terms(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["term"].strip()]


def highlight(text, terms):
    for t in sorted(terms, key=lambda t: -len(t["term"])):
        text = re.sub(rf"(?<![\w-])({re.escape(t['term'])})(?![\w-])", rf"{GREEN}\1{END}", text, flags=re.I)
    return text


def hits(text, terms):
    return sum(len(re.findall(rf"(?<![\w-]){re.escape(t['term'])}(?![\w-])", text, re.I)) for t in terms)


def to_wav(tmp: Path, a, terms) -> Path:
    wav = tmp / "note.wav"
    if a.say:
        subprocess.run(["say", "-v", a.voice, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(wav),
                        spoken(a.say, terms)], check=True)
    elif a.file:
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", a.file, str(wav)], check=True)
    else:
        try:
            import sounddevice as sd
            import soundfile as sf
        except ImportError:
            sys.exit("--record needs: pip install sounddevice")
        print(f"{BOLD}Recording {a.record} s ... speak now{END}")
        audio = sd.rec(int(a.record * 16000), samplerate=16000, channels=1, dtype="int16")
        sd.wait()
        sf.write(str(wav), audio, 16000)
    return wav


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--say", help="text to speak with a macOS voice (terms are pronounced from terms.csv)")
    src.add_argument("--file", help="an audio file (any format macOS reads, e.g. Voice Memos .m4a)")
    src.add_argument("--record", type=float, help="record this many seconds from the microphone")
    ap.add_argument("--voice", default="Samantha")
    ap.add_argument("--model", default="faster-whisper-tiny")
    ap.add_argument("--terms", default="vocab/terms.csv")
    ap.add_argument("--play", action="store_true", help="play the audio before transcribing")
    a = ap.parse_args()

    st = get_settings()
    terms = load_terms(a.terms)
    size = a.model.replace("faster-whisper-", "")
    device, compute = st.device, st.compute_type
    model = _get_model(size, device, compute)
    base = {"chunking": {"pack_segments": True}, "decoding": {"language": "en"}}
    with_vocab = {**base, "decoding": {"language": "en", "vocabulary": {"name": "terms", "terms": [t["term"] for t in terms]}}}

    with tempfile.TemporaryDirectory() as tmp:
        wav = to_wav(Path(tmp), a, terms)
        if a.play:
            subprocess.run(["afplay", str(wav)])
        from faster_whisper import decode_audio
        audio = decode_audio(str(wav), sampling_rate=16000)
        print(f"\n{DIM}{a.model} on {device}/{compute}, {len(audio) / 16000:.1f} s of audio, "
              f"{len(terms)} terms in the list{END}")
        if a.say:
            print(f"\n{BOLD}Said:{END}            {highlight(a.say, terms)}")
        list(model.transcribe(audio, language="en", beam_size=1)[0])  # warm-up, so neither timing pays for it
        results = {}
        for label, raw in (("Without terms", base), ("With terms", with_vocab)):
            cfg = RunConfig.model_validate(raw)
            kw = FasterWhisperWrapper.decode_kwargs(cfg)
            if "initial_prompt" in kw:
                kw["initial_prompt"], _ = prompt_tokens(model, (size, device, compute), kw["initial_prompt"])
            t = time.perf_counter()
            segs, _ = model.transcribe(audio, **kw)
            text = " ".join(s.text.strip() for s in segs)
            results[label] = (text, time.perf_counter() - t)
        for label, (text, secs) in results.items():
            score = f"  {hits(text, terms)}/{hits(a.say, terms)} terms right" if a.say else ""
            print(f"{BOLD}{label + ':':<17}{END}{highlight(text, terms)}\n{DIM}{'':<17}{secs:.2f} s{score}{END}")
        print()
