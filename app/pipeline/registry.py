from typing import Callable

from pydantic import BaseModel

from app.config import Settings

from .faster_whisper_wrapper import FasterWhisperWrapper, faster_whisper_options
from .model_wrapper import ModelWrapper, StubModelWrapper, StubOptions, StubPreparedWrapper
from .run_config import NoOptions
from .whisper_cpp import WHISPER_CPP_SIZES, WhisperCppOptions

FASTER_WHISPER_SIZES = ("tiny", "base", "small", "medium")


class TargetUnavailable(RuntimeError):
    """The model exists, but not for the execution target that asked for it."""


class ModelRegistry:
    """One registry for every execution target. Device and precision come from settings as defaults and are
    recorded per run in config.model_options (see faster_whisper_wrapper.py). whisper.cpp models are listed so the
    same RunConfig/options validation works on host and Android, but they have no in-process server factory."""

    def __init__(self, settings: Settings):
        self._factories: dict[str, Callable[[], ModelWrapper]] = {
            "stub": lambda: StubModelWrapper(settings.stub_sleep_seconds),
            "stub-prepared": lambda: StubPreparedWrapper(settings.stub_sleep_seconds),
        }
        # model-specific settings accepted under config.model_options (anything undeclared is rejected)
        self._options: dict[str, type[BaseModel]] = {"stub": StubOptions, "stub-prepared": StubOptions}
        self._targets: dict[str, set[str]] = {"stub": {"server"}, "stub-prepared": {"server"}}

        fw_options = faster_whisper_options(settings.device, settings.compute_type)
        for size in FASTER_WHISPER_SIZES:  # weights are downloaded from Hugging Face on first use
            name = f"faster-whisper-{size}"
            self._factories[name] = (lambda size=size: FasterWhisperWrapper(
                model_size=size, device=settings.device, compute_type=settings.compute_type))
            self._options[name] = fw_options
            self._targets[name] = {"server"}

        for size in WHISPER_CPP_SIZES:
            name = f"whisper-cpp-{size}"
            self._options[name] = WhisperCppOptions
            self._targets[name] = {"host", "android"}

    def names(self) -> list[str]:
        return sorted(set(self._factories) | set(self._options))

    def server_names(self) -> list[str]:
        """Models the in-process API worker can actually execute."""
        return sorted(n for n in self.names() if "server" in self._targets.get(n, set()))

    def targets(self, name: str) -> set[str]:
        return set(self._targets.get(name, set()))

    def get(self, name: str) -> ModelWrapper:
        if name in self._factories:
            return self._factories[name]()
        if name in self._options:
            raise TargetUnavailable(f"{name} is not an in-process server model; run it with a host/android executor")
        raise KeyError(name)

    def options_model(self, name: str) -> type[BaseModel]:
        return self._options.get(name, NoOptions)
