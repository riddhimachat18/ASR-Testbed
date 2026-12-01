import pytest

from app.config import Settings
from app.pipeline.registry import ModelRegistry, TargetUnavailable
from app.pipeline.run_config import ConfigInvalid, resolve_run_config
from app.pipeline.whisper_cpp import WhisperCppOptions, model_version_for

MODEL = "a" * 64
VAD = "b" * 64


def resolve(raw, model="whisper-cpp-tiny"):
    return resolve_run_config(model, raw, WhisperCppOptions)


def base(**overrides):
    raw = {
        "audio": {"preprocessing": "device"},
        "chunking": {"strategy": "none"},
        "model_options": {"model_sha256": MODEL},
    }
    raw.update(overrides)
    return raw


def test_whisper_cpp_method_is_hashable_without_execution_metadata():
    cfg, h = resolve(base())
    assert cfg["model_options"]["model_sha256"] == MODEL
    assert cfg["audio"]["preprocessing"] == "device"
    assert cfg["chunking"]["strategy"] == "none"
    # Same method with different execution settings resolves to the same hash.
    cfg2, h2 = resolve(base())
    assert h == h2
    assert "threads" not in cfg and "execution" not in cfg


def test_whisper_cpp_model_hash_is_required_and_part_of_the_method():
    with pytest.raises(ConfigInvalid) as e:
        resolve({"audio": {"preprocessing": "device"}, "chunking": {"strategy": "none"}})
    assert e.value.errors[0]["loc"][:2] == ["model_options", "model_sha256"]
    _, h = resolve(base())
    _, other = resolve(base(model_options={"model_sha256": "c" * 64}))
    assert h != other


def test_on_device_vad_requires_its_model_and_overlap():
    with pytest.raises(ConfigInvalid, match="vad_model_sha256"):
        resolve(base(chunking={"strategy": "vad", "vad": {"backend": "silero-whispercpp"}}))
    with pytest.raises(ConfigInvalid, match="vad_overlap_s"):
        resolve(base(chunking={"strategy": "vad", "vad": {"backend": "silero-whispercpp"}},
                     model_options={"model_sha256": MODEL, "vad_model_sha256": VAD}))
    cfg, h = resolve(base(chunking={"strategy": "vad", "vad": {"backend": "silero-whispercpp"}},
                          model_options={"model_sha256": MODEL, "vad_model_sha256": VAD,
                                         "vad_overlap_s": 0.1}))
    assert cfg["chunking"]["vad"]["backend"] == "silero-whispercpp"
    assert cfg["model_options"]["vad_model_sha256"] == VAD


def test_whisper_cpp_rejects_host_vad_backends_it_cannot_execute():
    with pytest.raises(ConfigInvalid, match="only VAD backend 'silero-whispercpp'"):
        resolve(base(audio={"preprocessing": "host"},
                     chunking={"strategy": "vad", "vad": {"backend": "silero"}}))


def test_faster_whisper_rejects_device_only_methods():
    reg = ModelRegistry(Settings(_env_file=None))
    options = reg.options_model("faster-whisper-tiny")
    with pytest.raises(ConfigInvalid, match="preprocessing 'host'"):
        resolve_run_config("faster-whisper-tiny",
                           {"audio": {"preprocessing": "device"}, "chunking": {"strategy": "none"}}, options)
    with pytest.raises(ConfigInvalid, match="silero-whispercpp"):
        resolve_run_config("faster-whisper-tiny",
                           {"chunking": {"strategy": "vad", "vad": {"backend": "silero-whispercpp"}}}, options)


def test_whisper_cpp_is_listed_for_host_and_android_but_not_server():
    reg = ModelRegistry(Settings(_env_file=None))
    assert {"whisper-cpp-tiny", "whisper-cpp-base"} <= set(reg.names())
    assert "whisper-cpp-tiny" not in reg.server_names()
    assert reg.targets("whisper-cpp-tiny") == {"host", "android"}
    assert reg.options_model("whisper-cpp-tiny") is WhisperCppOptions
    with pytest.raises(TargetUnavailable):
        reg.get("whisper-cpp-tiny")


def test_official_ggml_names_map_to_registry_versions(tmp_path):
    assert model_version_for("ggml-tiny.bin") == "whisper-cpp-tiny"
    assert model_version_for("ggml-base.en.bin") == "whisper-cpp-base"
    with pytest.raises(ValueError, match="cannot map"):
        model_version_for(tmp_path / "custom.bin")
