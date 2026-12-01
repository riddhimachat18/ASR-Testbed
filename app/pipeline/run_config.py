"""What exactly a run did: one strictly validated, hashable settings object.

Rules that make results reproducible:
  * extra="forbid" everywhere: a typo (beem_size) is an error, never silently ignored.
  * The STORED config is the fully resolved one (defaults filled in), so "omitted" and "explicit default" are the
    same run, and the row says what really happened even if the defaults change in a later release.
  * Settings that cannot apply are rejected (e.g. overlap with VAD chunking), so two equivalent configs cannot
    hash differently.
  * config_hash identifies model_version + resolved config: the leaderboard groups on it.
  * Settings added later whose default reproduces the old behaviour are HASH-NEUTRAL (HASH_NEUTRAL below): at
    that default they are left out of the stored config, so every existing config keeps its hash and its finished
    runs stay comparable and reusable. Set to anything else, they are stored and change the hash.
"""
import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AudioConfig(Strict):
    sample_rate: Literal[8000, 16000] = 16000  # rate the model sees; the stored original is never changed
    # host   = the shared AudioPreparer decodes/resamples to 16 kHz mono on the host before the model sees it
    # device = the original file is sent to the device and decoded/resampled there (whisper.cpp targets only)
    # Hash-neutral at "host", which is the only behaviour that existed before this setting.
    preprocessing: Literal["host", "device"] = "host"


class VadConfig(Strict):
    backend: Literal["silero", "webrtc", "silero-whispercpp"] = "silero"
    threshold: float = Field(0.5, gt=0, lt=1)
    min_speech_ms: int = Field(250, ge=0, le=10_000)
    min_silence_ms: int = Field(100, ge=0, le=10_000)
    speech_pad_ms: int = Field(30, ge=0, le=1_000)


class ChunkingConfig(Strict):
    # none = no host-side chunk plan; the runtime receives the whole file and applies its own 30 s windows
    strategy: Literal["vad", "fixed", "none"] = "vad"
    max_chunk_s: float = Field(30.0, gt=1, le=60)  # also the forced-cut fallback for VAD chunking
    overlap_s: float = Field(0.0, ge=0)            # fixed windows only
    vad: VadConfig | None = None                   # VAD chunking only
    # Part I: pack consecutive VAD segments into windows of up to max_chunk_s (the silence between them stays in).
    # Whisper encodes a fixed 30 s window whatever the chunk length, so fewer, fuller windows mean fewer encoder
    # passes. Off = one window per speech segment (the behaviour before Part I). Hash-neutral when off.
    pack_segments: bool = False

    @model_validator(mode="after")
    def _consistent(self):
        if self.strategy == "vad":
            if self.overlap_s != 0:
                raise ValueError("overlap_s applies only to strategy 'fixed'; leave it at 0 with 'vad'")
            if self.vad is None:
                self.vad = VadConfig()
        else:
            if self.vad is not None:
                raise ValueError("vad settings apply only to strategy 'vad'")
            if self.pack_segments:
                raise ValueError("pack_segments applies only to strategy 'vad'")
            if self.strategy == "none" and self.overlap_s != 0:
                raise ValueError("overlap_s applies only to strategy 'fixed'; leave it at 0 with 'none'")
            if self.strategy == "none" and self.max_chunk_s != 30.0:
                raise ValueError("max_chunk_s applies only to strategy 'vad' or 'fixed'")
            if self.strategy == "fixed" and self.overlap_s >= self.max_chunk_s / 2:
                raise ValueError("overlap_s must be less than half of max_chunk_s")
        return self


class VocabularyConfig(Strict):
    """Part J: company terms given to the decoder. Part of the config hash (it changes transcripts), so a run
    set records exactly which terms it was decoded with.

    prompt    the terms as Whisper's initial prompt ("previous text" before the first window): the model is
              more likely to spell what it has just "seen". Tokenized once per model and term list.
    hotwords  faster-whisper's hotwords: the same terms placed in the prompt slot of every window.
    """
    name: str = Field("custom", min_length=1, max_length=64)   # a label only, e.g. "field-maintenance"
    terms: list[str] = Field(min_length=1, max_length=200)
    mode: Literal["prompt", "hotwords"] = "prompt"
    prefix: str = Field("", max_length=200)                    # optional words before the list, e.g. "Glossary:"

    @field_validator("terms")
    @classmethod
    def _clean_terms(cls, v: list[str]) -> list[str]:
        out = [t.strip() for t in v]
        if any(not t or len(t) > 64 or "," in t for t in out):
            raise ValueError("terms must be 1-64 characters, without commas")
        if len({t.lower() for t in out}) != len(out):
            raise ValueError("terms must be unique (case-insensitive)")
        return out

    def text(self) -> str:
        """The exact text given to the model."""
        body = ", ".join(self.terms) + "."
        return f"{self.prefix.strip()} {body}" if self.prefix.strip() else body


class DecodingConfig(Strict):
    beam_size: int = Field(5, ge=1, le=20)
    temperature: float = Field(0.0, ge=0, le=1)
    language: str | None = Field(None, pattern=r"^[a-z]{2,3}$")  # None = auto-detect
    task: Literal["transcribe", "translate"] = "transcribe"
    vocabulary: VocabularyConfig | None = None  # Part J; hash-neutral when absent


class RunConfig(Strict):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: Literal[1] = 1
    audio: AudioConfig = Field(default_factory=AudioConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    decoding: DecodingConfig = Field(default_factory=DecodingConfig)
    model_options: dict[str, Any] = Field(default_factory=dict)  # validated per model by the registry

    @model_validator(mode="after")
    def _preprocessing_consistent(self):
        """Device-native audio cannot be segmented on the host.

        Host-side VAD/fixed windows need the decoded 16 kHz signal. A device target that keeps the original file
        must therefore either use whole-file mode or run VAD on the device (silero-whispercpp). Rejecting the
        impossible combinations keeps the config honest and prevents two different methods from looking equal.
        """
        if self.audio.preprocessing != "device":
            return self
        if self.chunking.strategy == "fixed":
            raise ValueError("device preprocessing cannot use host-side fixed chunking; use 'none' or 'vad'")
        if self.chunking.strategy == "vad" and self.chunking.vad is not None \
                and self.chunking.vad.backend != "silero-whispercpp":
            raise ValueError("device preprocessing with VAD requires backend 'silero-whispercpp'")
        return self


class NoOptions(Strict):
    """Options model for wrappers that declare none: any option is rejected."""


# (path in the resolved config, value that reproduces the behaviour from before the setting existed)
HASH_NEUTRAL: tuple[tuple[tuple[str, ...], Any], ...] = (
    (("audio", "preprocessing"), "host"),
    (("chunking", "pack_segments"), False),
    (("model_options", "condition_on_previous_text"), True),
    (("decoding", "vocabulary"), None),
)


def strip_hash_neutral(resolved: dict) -> dict:
    for path, neutral in HASH_NEUTRAL:
        node = resolved
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict) and path[-1] in node and node[path[-1]] == neutral:
            del node[path[-1]]
    return resolved


def config_hash(model_version: str, resolved: dict) -> str:
    payload = json.dumps({"model_version": model_version, "config": resolved},
                         sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _errors(e: ValidationError, prefix: tuple = ()) -> list[dict]:
    errs = json.loads(e.json(include_url=False, include_context=False))
    for err in errs:
        err["loc"] = [*prefix, *err["loc"]]
    return errs


class ConfigInvalid(Exception):
    def __init__(self, errors: list[dict]):
        super().__init__(errors)
        self.errors = errors


def resolve_run_config(model_version: str, raw: dict, options_model: type[BaseModel]) -> tuple[dict, str]:
    """Validate, fill in defaults, validate model-specific options. Returns (resolved dict, hash)."""
    try:
        cfg = RunConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigInvalid(_errors(e)) from e
    try:
        cfg.model_options = options_model.model_validate(cfg.model_options).model_dump(mode="json")
    except ValidationError as e:
        raise ConfigInvalid(_errors(e, ("model_options",))) from e
    # Optional runtime-specific cross-field rules (e.g. a whisper.cpp VAD file is required when the phone runs VAD).
    validator = getattr(options_model, "validate_config", None)
    if validator is not None:
        try:
            validator(cfg)
        except ValueError as e:
            raise ConfigInvalid([{"loc": ["config"], "msg": str(e), "type": "value_error"}]) from e
    resolved = strip_hash_neutral(cfg.model_dump(mode="json"))
    return resolved, config_hash(model_version, resolved)
