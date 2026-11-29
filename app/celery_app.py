"""Celery app + the single task. Start a worker with:

    celery -A app.celery_app worker --concurrency=4 --loglevel=info

Reliability model:
  * acks_late + reject_on_worker_lost: a message is acknowledged only after the task finishes, so if a
    worker process dies mid-task the broker redelivers it.
  * Redelivery alone is not enough: a dead worker leaves its run in 'processing', so claim() refuses the
    redelivered message. app/pipeline/recovery.py resets such runs. Both layers are safe to overlap because
    claim() and complete() are atomic and first-writer-wins.
"""
import logging

from celery import Celery
from celery.signals import setup_logging, worker_process_init, worker_ready

from app.config import get_settings
from app.observability.logging import configure_logging
from app.runtime import Runtime, build_runtime

log = logging.getLogger("celery_app")
settings = get_settings()

celery_app = Celery("asr", broker=settings.redis_url)  # no result backend: results live in our DB
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    task_default_queue="asr",
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # don't hoard messages: fair dispatch, less lost on a crash
    task_soft_time_limit=settings.task_soft_time_limit_s,
    task_time_limit=settings.task_hard_time_limit_s,
    # socket timeouts (from the Windows GPU setup): a slow or restarting Redis must not hang the worker forever
    broker_transport_options={"visibility_timeout": settings.visibility_timeout_s,
                              "socket_timeout": 30, "socket_connect_timeout": 30},
    broker_connection_retry_on_startup=True,
)

@setup_logging.connect
def _configure_worker_logging(**_):
    """Take over Celery's logging so worker lines are the same JSON (with run_id) as the API's."""
    configure_logging(settings.log_level, settings.log_format)


_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    """Built lazily, once per worker *child* process (never share an engine across fork)."""
    global _runtime
    if _runtime is None:
        _runtime = build_runtime(settings, settings.worker_db_pool_size, settings.worker_db_max_overflow)
    return _runtime


@celery_app.task(name="asr.process_run", acks_late=True, reject_on_worker_lost=True)
def process_run(run_id: str) -> None:
    get_runtime().processor.process(run_id)


@celery_app.task(name="asr.precompute_audio", acks_late=True, reject_on_worker_lost=True)
def precompute_audio(audio_id: str) -> None:
    """Resample, VAD, chunk plan and audio features for one file, ahead of any run (app/pipeline/precompute.py)."""
    get_runtime().precomputer.precompute(audio_id)


def _preload() -> None:
    from app.pipeline.precompute import parse_model_list, preload
    rt = get_runtime()
    names = parse_model_list(settings.preload_models)
    if names or settings.preload_vad:
        preload(rt.registry, rt.preparer, names, vad=settings.preload_vad and bool(names))


@worker_process_init.connect
def _preload_in_child(**_):
    """Prefork pool: each child builds its runtime and loads the models before taking its first task."""
    _preload()


@worker_ready.connect
def _preload_in_solo(sender=None, **_):
    """Solo and threads pools (e.g. --pool=solo on Windows) run tasks in this process, where
    worker_process_init never fires. With prefork this is the parent, which runs no tasks: skip it."""
    pool = getattr(getattr(sender, "controller", None), "pool", None)
    if pool is not None and type(pool).__module__.rsplit(".", 1)[-1] in ("solo", "threads"):
        _preload()
