"""The whisper.cpp method options shared by host and Android execution targets.

Only settings that change what the model sees or how it decodes belong here. Threads, warm/cold mode, the adb
serial, binary path and machine are execution metadata (see docs/ANDROID.md); they do not change config_hash.
The model file hash does belong in the method: f16 and q5_1 files are different methods even when both are called
"tiny", and a device run must prove which artifact it used.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import Field

from app.pipeline.run_config import RunConfig, Strict

WHISPER_CPP_SIZES = ("tiny", "base", "small", "medium")
_SHA256 = r"^[0-9a-f]{64}$"


class WhisperCppOptions(Strict):
    """config.model_options for every whisper-cpp-* model version."""

    model_sha256: str = Field(..., pattern=_SHA256)       # the exact ggml file the run used
    best_of: int = Field(5, ge=1, le=20)
    temperature_fallback: bool = False                    # whisper.cpp --no-fallback is the inverse
    prompt: str | None = Field(None, max_length=4096)     # runtime-specific initial prompt
    vad_model_sha256: str | None = Field(None, pattern=_SHA256)  # on-device Silero VAD file
    vad_overlap_s: float | None = Field(None, ge=0, le=1)  # whisper.cpp --vad-overlap

    @classmethod
    def validate_config(cls, cfg: RunConfig) -> None:
        """Rules that need both model_options and the generic audio/chunking settings."""
        opts = cls.model_validate(cfg.model_options)
        if opts.prompt and ("\n" in opts.prompt or "\r" in opts.prompt):
            raise ValueError("model_options.prompt must not contain newlines")
        vad = cfg.chunking.vad
        on_device_vad = (cfg.chunking.strategy == "vad" and vad is not None
                         and vad.backend == "silero-whispercpp")
        if cfg.chunking.strategy == "vad" and not on_device_vad:
            raise ValueError("whisper.cpp targets currently support only VAD backend 'silero-whispercpp'")
        if on_device_vad and opts.vad_model_sha256 is None:
            raise ValueError("chunking.vad.backend 'silero-whispercpp' requires model_options.vad_model_sha256")
        if on_device_vad and opts.vad_overlap_s is None:
            raise ValueError("chunking.vad.backend 'silero-whispercpp' requires model_options.vad_overlap_s")
        if not on_device_vad and opts.vad_model_sha256 is not None:
            raise ValueError("model_options.vad_model_sha256 is only valid with backend 'silero-whispercpp'")
        if not on_device_vad and opts.vad_overlap_s is not None:
            raise ValueError("model_options.vad_overlap_s is only valid with backend 'silero-whispercpp'")
        if cfg.chunking.strategy != "vad" and cfg.chunking.vad is not None:
            raise ValueError("vad settings apply only to strategy 'vad'")


def model_version_for(path: str | Path) -> str:
    """Map an official ggml file name to its registry model version (ggml-tiny.bin -> whisper-cpp-tiny)."""
    stem = Path(path).stem
    if stem.startswith("ggml-"):
        stem = stem[len("ggml-"):]
    size = stem.split(".", 1)[0].split("-", 1)[0]
    if size not in WHISPER_CPP_SIZES:
        raise ValueError(f"cannot map {path!s} to a whisper-cpp-* model version; expected ggml-<size>.bin")
    return f"whisper-cpp-{size}"
