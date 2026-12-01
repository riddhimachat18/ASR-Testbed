import os
from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables (or an env file).

    The env file is .env unless ASR_ENV_FILE names another one (the GPU machine uses ASR_ENV_FILE=.env.gpu).
    One Settings class serves CPU and GPU machines; only the values differ.
    """

    model_config = SettingsConfigDict(env_file=os.environ.get("ASR_ENV_FILE", ".env"), extra="ignore")

    data_root: str = "./data/blobs"
    database_url: str = "sqlite:///./data/app.db"
    storage_backend: str = "local"  # "local" now, "s3" later
    inference_sample_rate: int = 16000  # model-side constant, NOT baked into storage
    max_upload_bytes: int = 500 * 1024 * 1024
    worker_threads: int = 4
    stub_sleep_seconds: float = 0.5

    # --- inference hardware (Part H) ---
    # Defaults for runs submitted on this machine. They are written into each run's config.model_options, so they
    # are part of the config hash: a CPU int8 run and a GPU float16 run never share a leaderboard row.
    device: Literal["cpu", "cuda"] = "cpu"
    compute_type: str = "int8"  # validated per run by FasterWhisperOptions (float16 needs cuda)
    # Silero VAD device. Keep "cpu" on every machine: VAD is tiny, and identical chunk boundaries on both
    # machines mean CPU and GPU runs differ only in the recognition model.
    vad_device: Literal["cpu", "cuda"] = "cpu"

    # --- precompute and preload (Part J) ---
    # Models each worker loads when it starts, comma-separated (e.g. "faster-whisper-tiny,faster-whisper-base"),
    # so no request pays the 1-5 s load. Empty = load on first use, as before. The VAD model loads too when set.
    preload_models: str = ""
    preload_vad: bool = True
    # Encoder-output cache across memory levels (app/pipeline/encoder_cache.py). Off by default: benchmarks of
    # model speed must run the encoder. Exact (bit-identical decoder input), so it is not part of the config hash;
    # each run records what the cache did in profile.decoder.encoder_cache.
    encoder_cache: bool = False
    encoder_cache_ram_mb: int = 256       # per worker process; 0 = no RAM level
    encoder_cache_disk_mb: int = 4096     # 0 = no disk level
    encoder_cache_dir: str = "./data/encoder_cache"
    encoder_cache_object: bool = False    # also keep outputs in the storage backend (S3/MinIO) under encoder/
    encoder_cache_admit_after: int = 2    # requests before an item is admitted to RAM

    # --- on-device execution (scripts/whisper_cpp_bench.py) ---
    # Where the runner executes: target, transport, staging directory and thread count. They describe an execution,
    # not a model or runtime, so they carry neutral names. Recorded in `execution`/`profile.runtime`, never in the
    # method hash. Machine settings, like DEVICE; a phone host and a control host keep their own .env. Flags win.
    execution_target: Literal["android", "host"] = "android"  # which machine runs the CLI
    android_adb: str = ""           # empty = adb on PATH, then the Android SDK's platform-tools/adb
    android_home: str = ""          # SDK root; empty = ANDROID_SDK_ROOT, then the platform default install dir
    android_remote_root: str = "/data/local/tmp/asr-bench"  # on-device staging directory
    execution_threads: int = 4      # the CLI's -t; execution metadata, not part of the method

    # whisper.cpp pins. Naming these after the runtime is correct while it is the only on-device runtime.
    whisper_cpp_android_binary: str = "build/android/bin/whisper-cli"
    whisper_cpp_host_binary: str = "build/bin/whisper-cli"
    whisper_cpp_model: str = "data/models/ggml-tiny.bin"  # path only: the file's SHA-256 is the method
    whisper_cpp_version: str = "v1.9.6"  # pinned tag; the binary's own --version wins when it reports one

    # --- evaluation ---
    normalizer: str = "whisper-en-v1"  # text normalization for new scores; see app/evaluation/metrics.py
    db_pool_size: int = 20
    db_max_overflow: int = 20
    db_pool_timeout: int = 30

    # --- S3 / MinIO (used when STORAGE_BACKEND=s3) ---
    s3_bucket: str = "asr-audio"
    s3_endpoint_url: str | None = None  # e.g. http://localhost:9000 for MinIO; unset for AWS
    s3_region: str = "us-east-1"
    s3_access_key_id: str | None = None  # unset = AWS default credential chain (env vars, instance role, ...)
    s3_secret_access_key: str | None = None
    s3_prefix: str = ""  # lets several environments share one bucket

    # --- queue (Part E) ---
    queue_backend: str = "inprocess"  # "inprocess" | "celery"
    redis_url: str = "redis://localhost:6379/0"
    worker_db_pool_size: int = 2  # each Celery child process runs one task at a time
    worker_db_max_overflow: int = 2
    task_soft_time_limit_s: int = 600  # task gets SoftTimeLimitExceeded -> run is marked failed cleanly
    task_hard_margin_s: int = 60  # hard kill = soft + margin
    visibility_timeout_s: int = 3600  # Redis redelivers unacked messages after this

    # --- observability ---
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    metrics_token: str | None = None  # if set, /metrics requires "Authorization: Bearer <token>"
    # Dashboard (/dashboard): read-only views of runs, stage timings and audio features. It shows transcripts, so
    # set DASHBOARD_TOKEN (then open /dashboard?token=...) or disable it on any machine reachable by others.
    dashboard_enabled: bool = True
    dashboard_token: str | None = None
    dashboard_exports_dir: str = "results/exports"  # committed exports (e.g. GPU runs) shown next to live data

    # --- recovery sweep ---
    recovery_interval_s: int = 120  # 0 disables the background sweep
    stuck_after_s: int = 900  # 'processing' for longer than this => worker presumed dead
    queued_after_s: int = 900  # 'queued' and not (re)enqueued for this long => presumed orphaned
    max_attempts: int = 3  # a run that kills its worker this many times is failed, not retried forever
    recovery_batch: int = 1000

    @property
    def task_hard_time_limit_s(self) -> int:
        return self.task_soft_time_limit_s + self.task_hard_margin_s

    @model_validator(mode="after")
    def _check_timing_invariants(self):
        hard = self.task_hard_time_limit_s
        if self.stuck_after_s <= hard:
            raise ValueError(f"STUCK_AFTER_S ({self.stuck_after_s}) must exceed the hard task limit ({hard}), "
                             "otherwise healthy long-running tasks would be reset")
        if self.visibility_timeout_s <= hard:
            raise ValueError(f"VISIBILITY_TIMEOUT_S ({self.visibility_timeout_s}) must exceed the hard task limit ({hard})")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
