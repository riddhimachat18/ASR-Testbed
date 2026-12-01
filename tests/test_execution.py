"""Execution identity: two machines running the same method are two run sets; attempt noise is not identity."""
from types import SimpleNamespace

from app.pipeline.execution import attach_execution_key, execution_key, execution_key_from_profile
from scripts.whisper_cpp_bench import execution_meta, runtime_meta

BINARY_SHA = "b" * 64


def _args() -> SimpleNamespace:
    return SimpleNamespace(mode="warm-batch", threads=4, whisper_version="v1.9.6", serial="phone")


def _android_device() -> dict:
    return {"manufacturer": "samsung", "model": "SM-M346B", "device": "m34x", "soc_model": "s5e8825",
            "abi": "arm64-v8a", "android_release": "16", "sdk": "36",
            "build_fingerprint": "samsung/m34x:16/..."}


def _host_device() -> dict:
    return {"abi": "x86_64", "platform": "Linux-7.2.11-x86_64"}


def test_execution_key_is_the_same_from_export_metadata_and_a_run_profile(tmp_path):
    binary = tmp_path / "whisper-cli"
    binary.write_bytes(b"binary")
    args = _args()
    execution = attach_execution_key(execution_meta(args, "android-sm-m346b", _android_device(), binary))
    runtime = runtime_meta(args, "android-sm-m346b", _android_device(), binary)
    runtime["execution_key"] = execution["key"]
    assert execution_key({k: v for k, v in execution.items() if k != "key"}) == execution["key"]
    assert execution_key(runtime) == execution["key"]
    assert execution_key_from_profile({"runtime": runtime}) == execution["key"]


def test_same_method_on_phone_and_laptop_has_different_execution_keys(tmp_path):
    binary = tmp_path / "whisper-cli"
    binary.write_bytes(b"binary")
    args = _args()
    phone = execution_key(execution_meta(args, "android-sm-m346b", _android_device(), binary))
    laptop = execution_key(execution_meta(args, "laptop-x86", _host_device(), binary, target="host",
                                          transport="local"))
    assert phone and laptop and phone != laptop


def test_execution_key_ignores_battery_thermals_and_os_versions(tmp_path):
    binary = tmp_path / "whisper-cli"
    binary.write_bytes(b"binary")
    args = _args()
    base = execution_meta(args, "android-sm-m346b", _android_device(), binary)
    changed = {**base, "adb_serial": "other", "battery": {"level_pct": 3}, "peak_rss_mb": 999.0,
               "device": {**base["device"], "android_release": "17", "sdk": "37",
                          "build_fingerprint": "other"}}
    assert execution_key(base) == execution_key(changed)
    assert execution_key({**base, "threads": 8}) != execution_key(base)


def test_server_execution_key_ignores_library_patch_versions_and_peak_memory():
    runtime = {"target": "server", "mode": "per-file", "machine": "laptop", "device": "cpu",
               "compute_type": "int8", "vad_device": "cpu", "libs": {"faster-whisper": "1.0.0"},
               "python": "3.13.0", "peak_rss_mb": 100.0}
    changed = {**runtime, "libs": {"faster-whisper": "1.0.1"}, "python": "3.13.1", "peak_rss_mb": 500.0}
    assert execution_key(runtime) == execution_key(changed)
    assert execution_key({**runtime, "compute_type": "float16"}) != execution_key(runtime)
