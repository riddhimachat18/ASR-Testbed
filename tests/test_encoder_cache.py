"""Part J step 2: the encoder-output cache. Levels answer top-down, RAM admits on the second request, each level
evicts least-recently-used within its budget, and a hit gives the decoder the identical array."""
import io

import numpy as np
import pytest

from app.pipeline import encoder_cache as ec
from app.pipeline.encoder_cache import TieredCache, feature_key
from app.storage.local import LocalDiskStorage


def _arr(seed, n=1000):
    return np.random.default_rng(seed).standard_normal((1, n, 4)).astype("float32")  # 16 KB


def test_key_depends_on_exact_features_and_model():
    f = _arr(0)
    assert feature_key(f, "tiny/cpu/int8") == feature_key(f.copy(), "tiny/cpu/int8")
    assert feature_key(f, "tiny/cpu/int8") != feature_key(f, "base/cpu/int8")
    g = f.copy()
    g[0, 0, 0] += 1e-7
    assert feature_key(f, "m") != feature_key(g, "m")
    assert feature_key(f, "m") != feature_key(f.astype("float64"), "m")


def test_levels_admission_and_promotion(tmp_path):
    c = TieredCache(ram_bytes=1 << 20, disk_dir=str(tmp_path / "d"), admit_after=2)
    a = _arr(1)
    assert c.get("k1") == (None, "miss")           # 1st request: computed, then put
    c.put("k1", a)
    assert c.summary()["ram_items"] == 0           # one request only: not admitted to RAM
    got, tier = c.get("k1")                        # 2nd request: from disk, now frequent -> promoted
    assert tier == "disk" and np.array_equal(got, a) and got.dtype == a.dtype
    got, tier = c.get("k1")                        # 3rd: from RAM
    assert tier == "ram" and np.array_equal(got, a)
    s = c.summary()
    assert s["ram"]["hits"] == 1 and s["disk"]["hits"] == 1 and s["miss"]["count"] == 1


def test_ram_evicts_least_recently_used_within_budget(tmp_path):
    c = TieredCache(ram_bytes=40_000, disk_dir=None, admit_after=1)   # room for 2 arrays of 16 KB
    for k in ("a", "b", "c"):
        c.get(k)
        c.put(k, _arr(ord(k)))
    assert c.get("a")[1] == "miss"                 # a was evicted (oldest); no disk level to fall back on
    assert c.get("c")[1] == "ram" and c.summary()["ram"]["evictions"] == 1


def test_disk_evicts_oldest_over_budget_and_survives_a_restart(tmp_path):
    d = str(tmp_path / "d")
    c = TieredCache(ram_bytes=0, disk_dir=d, disk_bytes=40_000)
    for i, k in enumerate(("a", "b", "c")):
        c.put(k, _arr(i))
    assert c.summary()["disk"]["evictions"] >= 1 and c.get("a")[1] == "miss"
    again = TieredCache(ram_bytes=0, disk_dir=d)    # a new process finds what is left on disk
    assert again.get("c")[1] == "disk"


def test_object_level_fills_disk_on_a_hit(tmp_path):
    store = LocalDiskStorage(tmp_path / "obj")
    writer = TieredCache(ram_bytes=0, disk_dir=None, object_storage=store)
    writer.put("k", _arr(3))
    reader = TieredCache(ram_bytes=0, disk_dir=str(tmp_path / "d2"), object_storage=store)  # another machine
    got, tier = reader.get("k")
    assert tier == "object" and np.array_equal(got, _arr(3))
    assert reader.get("k")[1] == "disk"           # copied down on the first hit


def test_wrapper_skips_the_encoder_on_a_hit_and_records_levels(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from app.observability.tracing import Trace, activate
    from app.pipeline import faster_whisper_wrapper as fw
    from app.pipeline.run_config import RunConfig
    from tests.conftest import make_wav

    calls = []

    class Model:
        def encode(self, features):
            calls.append(1)
            return np.full((1, 4, 2), 0.5, dtype="float32")

        def transcribe(self, audio, **kw):
            out = self.encode(np.ones((80, 3000), dtype="float32"))
            assert np.array_equal(np.asarray(out), np.full((1, 4, 2), 0.5, dtype="float32"))
            return [SimpleNamespace(text=" hi", temperature=0.0)], None

    model = fw.instrument_model(Model(), model_id="tiny/cpu/int8")
    monkeypatch.setattr(fw, "_get_model", lambda *a: model)
    monkeypatch.setattr(ec, "to_storage", lambda arr: arr)    # no CTranslate2 in the test environment
    ec.configure(TieredCache(ram_bytes=1 << 20, disk_dir=str(tmp_path / "d")))
    try:
        cfg = RunConfig.model_validate({"decoding": {"language": "en"}})
        w = fw.FasterWhisperWrapper("tiny")
        for _ in range(3):
            trace = Trace("r")
            with activate(trace):
                assert w.transcribe(io.BytesIO(make_wav(1, 16000)), cfg, None) == "hi"
        assert len(calls) == 1                                  # encoder ran once, then disk, then RAM
        assert w.last_stats["encoder_cache"] == {"ram": 1}
        stages = {r["stage"] for r in trace.rows()}
        assert "cache.encoder" in stages and "model.encode" not in stages
    finally:
        ec.configure(None)


def test_cache_is_off_unless_configured():
    from app.config import Settings
    assert ec.from_settings(Settings(_env_file=None)) is None
    assert isinstance(ec.from_settings(Settings(_env_file=None, encoder_cache=True, encoder_cache_dir="/tmp/x")),
                      TieredCache)
