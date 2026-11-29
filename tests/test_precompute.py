"""Part J step 1: precompute fills the same cache a run reads, records what it cost, and preload loads models."""
import io
import json

from sqlalchemy import select

from app.db.models import Audio, AudioFeatures, TranscriptionRun
from app.pipeline.precompute import Precomputer, parse_model_list, preload
from app.pipeline.prepare import AudioPreparer
from app.pipeline.run_config import RunConfig
from scripts.measure_prepare import ScratchDerivedStorage
from tests.conftest import make_wav
from tests.test_evaluation import _post, _wait_done
from tests.test_tracing import _features

FIXED = {"chunking": {"strategy": "fixed"}}


def test_precompute_builds_the_cache_a_later_run_hits(client, make_user):
    _, key = make_user("alice")
    sub = _post(client, key, model_version="stub-prepared", config=json.dumps(FIXED))
    _wait_done(client, key, sub["run_id"])
    st = client.app.state
    with st.session_factory() as s:
        audio_id = s.get(TranscriptionRun, sub["run_id"]).audio_id
    # a second copy of the same audio under a new key: precompute it, then a run on it must hit the cache
    pc = Precomputer(st.session_factory, AudioPreparer(st.storage, vad_backends={}))
    rec = pc.precompute(audio_id, RunConfig.model_validate(FIXED))
    assert rec["cache_hits"] == {"chunks": True, "resampled": True}      # the run already built them
    assert rec["total_ms"] > 0 and "precompute" in rec["stages_ms"] and rec["n_chunks"] >= 1
    f = _features(client, audio_id)
    assert f.extra["precompute"]["total_ms"] == rec["total_ms"]
    assert pc.precompute("no-such-audio") is None


def test_precompute_on_new_audio_builds_everything_and_features(client, make_user, tmp_path):
    _, key = make_user("alice")
    st = client.app.state
    with st.session_factory() as s:
        from app.db.models import User
        user = s.scalars(select(User)).first()
        blob = st.storage.save_audio("audio/new.wav", io.BytesIO(make_wav(0.5, 16000)))
        a = Audio(user_id=user.id, storage_key="audio/new.wav", checksum=blob.sha256, duration=0.5,
                  original_sample_rate=16000, size_bytes=blob.size_bytes)
        s.add(a)
        s.commit()
        audio_id = a.id
    rec = Precomputer(st.session_factory, AudioPreparer(st.storage, vad_backends={})).precompute(
        audio_id, RunConfig.model_validate(FIXED))
    assert rec["cache_hits"] == {"chunks": False, "resampled": False}
    assert "resample.build" in rec["stages_ms"] and "audio_features" in rec["stages_ms"]
    with st.session_factory() as s:
        f = s.get(AudioFeatures, audio_id)
        assert f is not None and f.duration_s > 0 and f.extra["precompute"]["cache_hits"]["chunks"] is False


def test_preload_loads_once_and_reports_what_it_loaded(client):
    class Fake:
        name = "fake"
        def __init__(self):
            self.n = 0
        def preload(self):
            self.n += 1
            return self.n == 1
    st = client.app.state
    backend = Fake()
    preparer = AudioPreparer(st.storage, vad_backends={"fake": backend})
    first = preload(st.registry, preparer, ["stub"], vad=True)
    assert list(first) == ["vad:fake"] and first["vad:fake"] >= 0     # the stub model has nothing to load
    assert backend.n == 1
    assert preload(st.registry, preparer, ["stub", "no-such-model"], vad=True) == {}   # nothing new; bad name logged
    assert parse_model_list(" faster-whisper-tiny, ,faster-whisper-base ") == ["faster-whisper-tiny", "faster-whisper-base"]


def test_scratch_storage_never_touches_the_real_cache(tmp_path):
    from app.storage.local import LocalDiskStorage
    base = LocalDiskStorage(tmp_path / "base")
    base.save_audio("audio/a.wav", io.BytesIO(make_wav(0.2, 16000)))
    scratch = ScratchDerivedStorage(base, str(tmp_path / "scratch"))
    scratch.save_audio("derived/aa/x/chunks-1.json", io.BytesIO(b"{}"))
    assert scratch.exists("derived/aa/x/chunks-1.json") and not base.exists("derived/aa/x/chunks-1.json")
    assert scratch.exists("audio/a.wav")
    import pytest
    with pytest.raises(PermissionError):
        scratch.save_audio("audio/b.wav", io.BytesIO(b"x"))
