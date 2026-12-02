"""Company scenario: one upload becomes one Audio row and two runs that differ only by decoding.vocabulary."""
import json
import time

from sqlalchemy import select

from app.db.models import Audio, Dataset, ReferenceTranscript, TranscriptionRun
from tests.conftest import make_wav

TERMS = ["Kwikseal", "RX-40", "LOTO", "PTW"]


def _post_scenario(client, key, terms=TERMS, **extra):
    data = {"terms": json.dumps(terms), "model_version": "stub", **extra}
    return client.post("/scenarios/company", headers={"X-API-Key": key}, data=data,
                       files={"file": ("a.wav", make_wav(0.2), "audio/wav")})


def _wait_done(client, key, run_id):
    end = time.time() + 5
    while time.time() < end:
        r = client.get(f"/runs/{run_id}", headers={"X-API-Key": key}).json()
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.02)
    raise AssertionError("timeout")


def test_one_upload_creates_one_audio_and_two_runs(client, make_user):
    _, key = make_user("alice")
    r = _post_scenario(client, key, dataset="company-scenario")
    assert r.status_code == 202, r.text
    body = r.json()
    assert [x["label"] for x in body["runs"]] == ["without_vocabulary", "with_vocabulary"]
    assert len({x["run_id"] for x in body["runs"]}) == 2
    assert len(list(client.app.state.storage.list_keys())) == 1

    with client.app.state.session_factory() as s:
        audios = s.scalars(select(Audio)).all()
        assert len(audios) == 1 and audios[0].id == body["audio_id"]
        ds = s.get(Dataset, audios[0].dataset_id)
        assert ds.name == "company-scenario"
        runs = {run.id: run for run in s.scalars(select(TranscriptionRun)).all()}
        assert len(runs) == 2
        assert all(run.audio_id == body["audio_id"] for run in runs.values())
        base = runs[body["runs"][0]["run_id"]]
        vocab = runs[body["runs"][1]["run_id"]]
        assert "vocabulary" not in base.config["decoding"]
        vocab_cfg = vocab.config["decoding"]["vocabulary"]
        assert vocab_cfg["name"] == "company-scenario"
        assert vocab_cfg["terms"] == TERMS
        assert vocab_cfg["mode"] == "prompt"
        base_decoding = {k: v for k, v in base.config["decoding"].items() if k != "vocabulary"}
        vocab_decoding = {k: v for k, v in vocab.config["decoding"].items() if k != "vocabulary"}
        assert base_decoding == vocab_decoding
        assert base.config["chunking"] == vocab.config["chunking"]
        assert base.config_hash != vocab.config_hash
        assert len(base.config_hash) == 64 and len(vocab.config_hash) == 64

    for item in body["runs"]:
        done = _wait_done(client, key, item["run_id"])
        assert done["status"] == "done"
        result = client.get(f"/runs/{item['run_id']}/result", headers={"X-API-Key": key}).json()
        assert result["transcript"] == "this is a dummy transcript"


def test_baseline_hash_matches_a_normal_single_run(client, make_user):
    _, key = make_user("alice")
    scenario = _post_scenario(client, key).json()
    config = json.dumps({"chunking": {"pack_segments": True}, "decoding": {"language": "en"}})
    regular = client.post("/audio", headers={"X-API-Key": key},
                          data={"model_version": "stub", "config": config},
                          files={"file": ("a.wav", make_wav(0.2), "audio/wav")})
    assert regular.status_code == 202, regular.text
    run = _wait_done(client, key, regular.json()["run_id"])
    assert run["config_hash"] == scenario["runs"][0]["config_hash"]


def test_reference_scores_both_runs_and_hotwords_mode_is_accepted(client, make_user):
    _, key = make_user("alice")
    r = _post_scenario(client, key, mode="hotwords", reference="this is a dummy transcript",
                       language="en", dataset="company-scenario")
    assert r.status_code == 202, r.text
    for item in r.json()["runs"]:
        done = _wait_done(client, key, item["run_id"])
        assert done["status"] == "done" and done["wer"] == 0.0
    with client.app.state.session_factory() as s:
        assert s.scalar(select(ReferenceTranscript)) is not None
        vocab = s.get(TranscriptionRun, r.json()["runs"][1]["run_id"]).config["decoding"]["vocabulary"]
        assert vocab["mode"] == "hotwords"


def test_invalid_terms_are_rejected_before_the_blob_is_stored(client, make_user):
    _, key = make_user("alice")
    r = _post_scenario(client, key, terms=["a,b"])
    assert r.status_code == 422, r.text
    assert list(client.app.state.storage.list_keys()) == []


def test_terms_must_be_a_json_array_of_strings(client, make_user):
    _, key = make_user("alice")
    for value in ("not json", json.dumps({"term": "x"}), json.dumps([1, 2])):
        r = client.post("/scenarios/company", headers={"X-API-Key": key},
                        data={"terms": value, "model_version": "stub"},
                        files={"file": ("a.wav", make_wav(0.2), "audio/wav")})
        assert r.status_code == 422, r.text
    assert list(client.app.state.storage.list_keys()) == []


def test_scenario_requires_an_api_key(client):
    r = client.post("/scenarios/company", data={"terms": json.dumps(TERMS), "model_version": "stub"},
                    files={"file": ("a.wav", make_wav(0.2), "audio/wav")})
    assert r.status_code == 401
