import hmac
import json
import logging

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, Response, UploadFile

from app.db.models import User
from app.observability.logging import log_event
from app.observability.metrics import collect_metrics
from app.services import audio_service as svc

from .deps import get_current_user, get_service
from app.evaluation.service import leaderboard

from .deps import get_db
from .schemas import (LeaderboardRow, ReferenceBody, ReferenceResponse, ResultResponse,
                      RunStatusResponse, ScenarioRun, ScenarioSubmitResponse, SubmitResponse)

router = APIRouter()
log = logging.getLogger("api")


def _submit_or_http(service: svc.AudioService, user: User, filename: str, stream, model_version: str,
                    configs: list[dict], *, dataset_name: str | None = None,
                    reference_text: str | None = None):
    """Map service exceptions to HTTP once, so /audio and /scenarios/company share the same contract."""
    try:
        return service.submit_runs(user, filename, stream, model_version, configs,
                                   dataset_name=dataset_name, reference_text=reference_text)
    except svc.UnsupportedFormat as e:
        raise HTTPException(415, str(e))
    except svc.UploadTooLarge as e:
        raise HTTPException(413, str(e))
    except svc.InvalidAudio as e:
        raise HTTPException(422, f"Could not decode audio: {e}")
    except svc.UnknownModel as e:
        raise HTTPException(422, f"Unknown model_version: {e}")
    except svc.InvalidConfig as e:
        raise HTTPException(422, e.errors)


@router.get("/healthz")
def healthz():
    return {"ok": True}


@router.post("/audio", status_code=202, response_model=SubmitResponse)
def submit_audio(
    request: Request,
    file: UploadFile = File(...),
    model_version: str = Form("stub"),
    config: str = Form("{}"),
    dataset: str | None = Form(None),
    reference: str | None = Form(None),
    user: User = Depends(get_current_user),
    service: svc.AudioService = Depends(get_service),
):
    try:
        cfg = json.loads(config)
        if not isinstance(cfg, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(422, "config must be a JSON object")
    audio, runs = _submit_or_http(service, user, file.filename or "", file.file, model_version, [cfg],
                                  dataset_name=dataset, reference_text=reference)
    run = runs[0]
    request.app.state.queue.enqueue(run.id)  # after commit so the worker can see the row
    log_event(log, "run.submitted", run_id=run.id, audio_id=audio.id, model_version=model_version,
              config_hash=run.config_hash, size_bytes=audio.size_bytes, duration_s=round(audio.duration, 2),
              dataset=dataset, user_id=user.id)
    return SubmitResponse(audio_id=audio.id, run_id=run.id, status=run.status.value)


@router.post("/scenarios/company", status_code=202, response_model=ScenarioSubmitResponse)
def submit_company_scenario(
    request: Request,
    file: UploadFile = File(...),
    terms: str = Form(...),
    mode: str = Form("prompt"),
    model_version: str = Form("faster-whisper-tiny"),
    language: str | None = Form("en"),
    pack_segments: bool = Form(True),
    dataset: str | None = Form("company-scenario"),
    reference: str | None = Form(None),
    name: str = Form("company-scenario"),
    user: User = Depends(get_current_user),
    service: svc.AudioService = Depends(get_service),
):
    """One upload, two runs that differ only by decoding.vocabulary.

    The baseline is queued first, so a comparison never depends on a second upload and both runs share one Audio
    row, checksum, reference and dataset. This is the same RunConfig path as /audio; there is no second inference
    path and no schema migration.
    """
    try:
        term_list = json.loads(terms)
    except (json.JSONDecodeError, TypeError) as e:
        raise HTTPException(422, f"terms must be a JSON array of strings: {e}")
    if not isinstance(term_list, list) or not all(isinstance(t, str) for t in term_list):
        raise HTTPException(422, "terms must be a JSON array of strings")

    mode = (mode or "").strip() or "prompt"
    language = (language or "").strip() or None
    if language == "auto":
        language = None
    dataset = (dataset or "").strip() or None
    name = (name or "").strip() or "company-scenario"
    reference_text = reference if reference and reference.strip() else None

    base = {"chunking": {"pack_segments": pack_segments}, "decoding": {"language": language}}
    with_vocab = {
        "chunking": {"pack_segments": pack_segments},
        "decoding": {
            "language": language,
            "vocabulary": {"name": name, "terms": term_list, "mode": mode},
        },
    }
    audio, runs = _submit_or_http(service, user, file.filename or "", file.file, model_version,
                                  [base, with_vocab], dataset_name=dataset, reference_text=reference_text)
    for run in runs:
        request.app.state.queue.enqueue(run.id)  # after commit so the worker can see the rows
    log_event(log, "scenario.submitted", audio_id=audio.id, run_ids=[r.id for r in runs],
              config_hashes=[r.config_hash for r in runs], model_version=model_version, terms=len(term_list),
              mode=mode, dataset=dataset, size_bytes=audio.size_bytes, duration_s=round(audio.duration, 2),
              user_id=user.id)
    labels = ["without_vocabulary", "with_vocabulary"]
    return ScenarioSubmitResponse(
        audio_id=audio.id,
        runs=[ScenarioRun(label=label, run_id=run.id, status=run.status.value, config_hash=run.config_hash)
              for label, run in zip(labels, runs, strict=True)],
    )


def _status_payload(run) -> RunStatusResponse:
    return RunStatusResponse(
        id=run.id, audio_id=run.audio_id, model_version=run.model_version,
        status=run.status.value, error=run.error, latency=run.latency, created_at=run.created_at,
        wer=run.wer, cer=run.cer, config_hash=run.config_hash, config=run.config,
    )


@router.get("/runs/{run_id}", response_model=RunStatusResponse)
def get_run(run_id: str, user: User = Depends(get_current_user), service: svc.AudioService = Depends(get_service)):
    try:
        return _status_payload(service.get_status(user, run_id))
    except svc.NotFound:
        raise HTTPException(404, "Run not found")


@router.get("/runs/{run_id}/result", response_model=ResultResponse)
def get_result(run_id: str, user: User = Depends(get_current_user), service: svc.AudioService = Depends(get_service)):
    try:
        run = service.get_result(user, run_id)
    except svc.NotFound:
        raise HTTPException(404, "Run not found")
    except svc.NotReady as e:
        raise HTTPException(409, f"Run is {e}, not done")
    return ResultResponse(run_id=run.id, model_version=run.model_version,
                          transcript=run.transcript or "", latency=run.latency,
                          wer=run.wer, cer=run.cer)


@router.put("/audio/{audio_id}/reference", response_model=ReferenceResponse)
def put_reference(audio_id: str, body: ReferenceBody, user: User = Depends(get_current_user),
                  service: svc.AudioService = Depends(get_service)):
    try:
        n = service.set_reference(user, audio_id, body.text, body.language, body.source)
    except svc.NotFound:
        raise HTTPException(404, "Audio not found")
    return ReferenceResponse(audio_id=audio_id, runs_rescored=n)


@router.get("/datasets/{name}/leaderboard", response_model=list[LeaderboardRow])
def dataset_leaderboard(name: str, user: User = Depends(get_current_user), db=Depends(get_db)):
    rows = leaderboard(db, user.id, name)
    if rows is None:
        raise HTTPException(404, "Dataset not found")
    return rows


@router.get("/config/schema")
def config_schema(request: Request, user: User = Depends(get_current_user)):
    """Everything a client may put in `config`: defaults, JSON schema, and per-model options."""
    from app.pipeline.run_config import RunConfig
    reg = request.app.state.registry
    return {
        "defaults": RunConfig().model_dump(mode="json"),
        "json_schema": RunConfig.model_json_schema(),
        "models": {n: reg.options_model(n).model_json_schema() for n in reg.names()},
        "targets": {n: sorted(reg.targets(n)) for n in reg.names()},
    }


@router.get("/metrics", include_in_schema=False)
def metrics(request: Request, authorization: str | None = Header(default=None)):
    """Prometheus text format: runs by status/model, age of the oldest queued run, broker queue length."""
    token = request.app.state.settings.metrics_token
    if token and not hmac.compare_digest(authorization or "", f"Bearer {token}"):
        raise HTTPException(401, "Missing or invalid metrics token")
    body = collect_metrics(request.app.state.session_factory, request.app.state.queue)
    return Response(body, media_type="text/plain; version=0.0.4; charset=utf-8")
