"""Identity for *where and how* a run executed, separate from the method.

`config_hash` answers "what was asked for" and stays stable across machines. This module answers "where did it
run": target, machine, mode, threads, binary build, device/accelerator and library versions. It is deliberately
not part of the method hash, but it is part of run identity: two executions of the same method on a phone and a
laptop must not be pooled in a leaderboard or mixed in an export.

Only stable fields belong here. Battery level, thermal state, peak RSS and wall-clock timestamps are evidence
about a particular attempt, not part of the execution identity.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

# Fields that describe a particular attempt, not the execution. They are recorded in metadata but never hashed.
VOLATILE = frozenset({
    "adb_serial", "battery", "device_state_before", "device_state_after", "host_wall_s", "host_adb_wall_s",
    "peak_rss_mb", "started_at", "exported_at", "path", "size_bytes",
})

# Hardware identity, not the state of the moment: OS/software versions and kernel strings are recorded but do not
# split a run set, because an update would otherwise look like a different machine.
_ANDROID_DEVICE_FIELDS = ("manufacturer", "model", "device", "soc_model", "abi")
_HOST_DEVICE_FIELDS = ("abi",)


def _clean(value: Any) -> Any:
    """Drop empty values recursively so omitted and null fields canonicalise the same way."""
    if isinstance(value, dict):
        out = {k: _clean(v) for k, v in value.items() if k not in VOLATILE}
        return {k: v for k, v in out.items() if v not in (None, "", {}, [])}
    if isinstance(value, list):
        return [_clean(v) for v in value if v not in (None, "", {}, [])]
    return value


def _target(value: dict) -> str:
    target = value.get("target")
    if target:
        return str(target)
    device = value.get("device")
    if isinstance(device, str) and device in ("android", "host"):
        return device
    # Server runtimes before the target field existed still carried device/compute_type/libs.
    if any(k in value for k in ("compute_type", "gpu", "libs", "vad_device")):
        return "server"
    return "server"


def canonical_execution(value: dict | None) -> dict:
    """The stable, comparable part of an execution description.

    Accepts either the `execution` object written by an external executor or a `profile.runtime` object from a
    database run. Both produce the same shape for the same execution.
    """
    if not value:
        return {}
    target = _target(value)
    if target == "server":
        device = value.get("device")
        if isinstance(device, dict):
            device = device.get("device") or device.get("type")
        spec = {
            "target": "server",
            "machine": value.get("machine"),
            "mode": value.get("mode") or "per-file",
            "device": device,
            "compute_type": value.get("compute_type"),
            "gpu": value.get("gpu"),
            "vad_device": value.get("vad_device"),
        }
        return _clean(spec)

    binary = value.get("binary") if isinstance(value.get("binary"), dict) else {}
    device = value.get("device") if isinstance(value.get("device"), dict) else {}
    fields = _ANDROID_DEVICE_FIELDS if target == "android" else _HOST_DEVICE_FIELDS
    spec = {
        "target": target,
        "machine": value.get("machine"),
        "mode": value.get("mode"),
        "threads": value.get("threads"),
        "binary": {
            "sha256": binary.get("sha256") or value.get("binary_sha256"),
            "version": binary.get("version") or value.get("version"),
        },
        "device": {k: device.get(k) for k in fields},
    }
    return _clean(spec)


def execution_key(value: dict | None) -> str | None:
    """Stable hash of an execution description; None when there is nothing to identify."""
    spec = canonical_execution(value)
    if not spec:
        return None
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def execution_from_runtime(runtime: dict | None) -> dict:
    """Canonical execution for an in-process server run, recorded by app.pipeline.runtime_info."""
    return canonical_execution(runtime)


def execution_from_meta(meta: dict | None, rows: list[dict] | None = None) -> dict:
    """Execution description from export metadata, falling back to the first row's profile."""
    if meta:
        for key in ("execution", "runtime"):
            value = meta.get(key)
            if isinstance(value, dict) and value:
                return value
    for row in rows or []:
        profile = row.get("profile") or {}
        for key in ("execution", "runtime"):
            value = profile.get(key)
            if isinstance(value, dict) and value:
                return value
    return {}


def execution_key_from_profile(profile: dict | None) -> str | None:
    """Execution key for a run row, including rows written before this field existed."""
    if not profile:
        return None
    execution = profile.get("execution")
    if isinstance(execution, dict):
        key = execution.get("key") or execution_key(execution)
        if key:
            return key
    runtime = profile.get("runtime")
    if isinstance(runtime, dict):
        return runtime.get("execution_key") or execution_key(runtime)
    return None


def execution_summary(value: dict | None) -> dict:
    """Small display/comparison view; the full description stays in the run/export metadata."""
    spec = canonical_execution(value)
    if not spec:
        return {}
    device = spec.get("device")
    if isinstance(device, dict):
        device = device.get("model") or device.get("device") or device.get("abi")
    return {"key": execution_key(value), "target": spec.get("target"), "machine": spec.get("machine"),
            "mode": spec.get("mode"), "threads": spec.get("threads"), "device": device,
            "compute_type": spec.get("compute_type"),
            "binary": (spec.get("binary") or {}).get("sha256")}


def execution_summary_from_profile(profile: dict | None) -> dict:
    if not profile:
        return {}
    if isinstance(profile.get("execution"), dict):
        return execution_summary(profile["execution"])
    return execution_summary(profile.get("runtime"))


def attach_execution_key(execution: dict) -> dict:
    """Return a copy carrying its key, for storage in export metadata/run profiles."""
    out = dict(execution or {})
    key = execution_key(out)
    if key:
        out["key"] = key
    return out
