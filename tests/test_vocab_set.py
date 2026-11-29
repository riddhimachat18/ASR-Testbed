"""Part J step 3: the vocabulary test set's term matching and CSV checks."""
from pathlib import Path

from scripts.make_vocab_set import check, load_sentences, load_terms, spoken, terms_in

T = [{"term": "RX-40", "group": "company", "say_as": "R X forty"},
     {"term": "weir", "group": "company", "say_as": ""},
     {"term": "Kwikseal", "group": "company", "say_as": "quick seal"}]


def test_terms_match_whole_words_case_insensitively():
    assert terms_in("Check the rx-40 and the WEIR, then the weir again.", T) == ["RX-40", "weir", "weir"]
    assert terms_in("The RX-400 and weirdly the RX-40s", T) == []


def test_spoken_text_uses_say_as_and_keeps_the_rest():
    assert spoken("Apply Kwikseal to the RX-40 by the weir.", T) == "Apply quick seal to the R X forty by the weir."


def test_check_flags_terms_in_control_and_missing_terms():
    problems, warnings = check(T, [{"id": "c1", "kind": "control", "text": "Clean the weir."},
                                   {"id": "j1", "kind": "jargon", "text": "Nothing here."}])
    assert any("control sentence contains" in p for p in problems)
    assert any("no term" in p for p in problems)
    assert any("'RX-40' is in only 0" in w for w in warnings)


def test_shipped_csvs_are_consistent():
    root = Path(__file__).resolve().parents[1] / "vocab"
    problems, warnings = check(load_terms(root / "terms.csv"), load_sentences(root / "sentences.csv"))
    assert problems == [] and warnings == []
