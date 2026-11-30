"""Part J step 3: decoding with a company vocabulary, and scoring term recall."""
import io
from types import SimpleNamespace

import numpy as np
import pytest

from app.pipeline.run_config import ConfigInvalid, RunConfig, VocabularyConfig, resolve_run_config
from app.pipeline.faster_whisper_wrapper import FasterWhisperOptions

V = {"name": "fm", "terms": ["Kwikseal", "RX-40", "weir"]}


def _hash(raw):
    return resolve_run_config("faster-whisper-tiny", raw, FasterWhisperOptions)


def test_vocabulary_is_hashed_and_absent_is_neutral():
    base = {"decoding": {"language": "en"}}
    _, h0 = _hash(base)
    cfg, h1 = _hash({"decoding": {"language": "en", "vocabulary": V}})
    _, h2 = _hash({"decoding": {"language": "en", "vocabulary": {**V, "terms": ["Kwikseal", "weir"]}}})
    assert len({h0, h1, h2}) == 3
    assert "vocabulary" not in _hash(base)[0]["decoding"]                 # old run sets keep their hash
    assert cfg["decoding"]["vocabulary"]["mode"] == "prompt"


def test_vocabulary_text_and_validation():
    assert VocabularyConfig(**V).text() == "Kwikseal, RX-40, weir."
    assert VocabularyConfig(**V, prefix="Glossary:").text() == "Glossary: Kwikseal, RX-40, weir."
    for bad in (["a,b"], ["x", "X"], [""], []):
        with pytest.raises(ConfigInvalid):
            _hash({"decoding": {"vocabulary": {"terms": bad}}})


def test_decode_kwargs_carry_the_prompt_or_hotwords():
    from app.pipeline.faster_whisper_wrapper import FasterWhisperWrapper as W
    p = W.decode_kwargs(RunConfig.model_validate({"decoding": {"vocabulary": V}}))
    h = W.decode_kwargs(RunConfig.model_validate({"decoding": {"vocabulary": {**V, "mode": "hotwords"}}}))
    assert p["initial_prompt"] == "Kwikseal, RX-40, weir." and "hotwords" not in p
    assert h["hotwords"] == "Kwikseal, RX-40, weir." and "initial_prompt" not in h
    assert "initial_prompt" not in W.decode_kwargs(RunConfig())


def test_prompt_is_tokenized_once_and_passed_as_token_ids(monkeypatch):
    from app.observability.tracing import Trace, activate
    from app.pipeline import faster_whisper_wrapper as fw
    from tests.conftest import make_wav

    encodes, seen = [], []

    class Tok:
        def encode(self, text, add_special_tokens=False):
            encodes.append(text)
            return SimpleNamespace(ids=[len(w) for w in text.split()])

    class Model:
        hf_tokenizer = Tok()

        def transcribe(self, audio, **kw):
            seen.append(kw["initial_prompt"])
            return [SimpleNamespace(text=" hi", temperature=0.0)], None

    fw._prompt_tokens.clear()
    monkeypatch.setattr(fw, "_get_model", lambda *a: Model())
    cfg = RunConfig.model_validate({"decoding": {"language": "en", "vocabulary": V}})
    w = fw.FasterWhisperWrapper("tiny")
    for _ in range(3):
        trace = Trace("r")
        with activate(trace):
            w.transcribe(io.BytesIO(make_wav(1, 16000)), cfg, None)
    assert encodes == [" Kwikseal, RX-40, weir."]                 # same string faster-whisper would encode
    assert seen == [[9, 6, 5]] * 3
    assert w.last_stats["vocab_tokens"] == 3 and w.last_stats["vocab_truncated"] is False
    hits = [r for r in trace.rows() if r["stage"] == "vocab.prompt"]
    assert hits and hits[0]["attrs"]["hit"] is True


def _row(utt, ref, hyp, errs=0, words=None):
    return {"utt_id": utt, "status": "done", "reference": ref, "transcript": hyp,
            "ref_words": words or len(ref.split()), "word_substitutions": errs}


def test_term_scoring_counts_recall_insertions_and_spaced_acronyms():
    from scripts.score_terms import clip_counts, score
    terms = [{"term": "Kwikseal", "group": "company", "pattern": "spelling"},
             {"term": "PTW", "group": "company", "pattern": "acronym"},
             {"term": "RX-40", "group": "company", "pattern": "code"}]
    a = {"1": _row("1", "Apply Kwikseal to the RX-40", "Apply quick seal to the RX 40", 2),
         "2": _row("2", "Raise a PTW now", "Raise a P.T.W. now"),
         "3": _row("3", "Close the gate", "Close the gate")}
    b = {"1": _row("1", "Apply Kwikseal to the RX-40", "Apply Kwikseal to the RX-40"),
         "2": _row("2", "Raise a PTW now", "Raise a PTW now"),
         "3": _row("3", "Close the gate", "Close the Kwikseal gate", 1)}
    res = score(clip_counts(a, terms, "whisper-en-v1"), clip_counts(b, terms, "whisper-en-v1"), terms, 200)
    assert res["recall"]["all"]["spoken"] == 3
    assert res["recall"]["all"]["a"] == pytest.approx(2 / 3, abs=1e-3)      # RX 40 and P T W match; quick seal does not
    assert res["recall"]["all"]["b"] == 1.0
    assert res["control_clips_with_a_false_term"] == {"clips": 1, "a": 0, "b": 1}
    assert res["wer_clips_without_terms"]["b"] > res["wer_clips_without_terms"]["a"]
