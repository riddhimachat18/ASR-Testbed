# ASR Research Testbed

A pipeline for benchmarking speech recognition (WER, CER, latency, real-time factor) so that a difference in a
result comes from the method under test, not from the infrastructure. FastAPI, Celery + Redis, Postgres,
local disk or S3/MinIO, Silero VAD, faster-whisper, jiwer. One code path serves CPU and GPU machines; only
settings differ. Every design decision and result is recorded in the design log (Claude doc, "ASR Research
Testbed: Design Log").

## Setup (CPU, macOS)

    pip install torch torchaudio            # CPU wheels
    pip install -r requirements.txt
    cp .env.example .env                    # set DATABASE_URL to Postgres, QUEUE_BACKEND=celery
    docker compose up -d postgres redis
    alembic upgrade head
    python -m scripts.create_user alice     # or, on an existing database: python -m scripts.rotate_keys
    python scripts/import_librispeech.py --source LibriSpeech/test-clean
    uvicorn app.main:factory --factory
    FORKED_BY_MULTIPROCESSING=1 celery -A app.celery_app worker --concurrency=1 --loglevel=info

GPU machine: see [docs/GPU.md](docs/GPU.md) (`ASR_ENV_FILE=.env.gpu`, `DEVICE=cuda`, `COMPUTE_TYPE=float16`).

On-device Android (no app; the phone runs whisper.cpp over adb): see [docs/ANDROID.md](docs/ANDROID.md). Android
uses the shared method config and persists normal `TranscriptionRun` rows (one per file); its export is a projection
of those rows. whisper.cpp vs the faster-whisper server is still a cross-runtime comparison, while Android vs a host
whisper.cpp run with the same method hash is hardware-only.

## Settings that decide what a run means

| Setting | Default | Effect |
|---|---|---|
| `DEVICE`, `COMPUTE_TYPE` | `cpu`, `int8` | Written into every faster-whisper run's `config.model_options`, so part of the config hash. Override per run with `model_options` |
| `model_options.temperature_fallback` | `false` | Whisper's random retry at higher temperatures. Off keeps decoding deterministic and compute bounded (decision in design log H.7) |
| `model_options.no_repeat_ngram_size`, `repetition_penalty` | `3`, `1.0` | Deterministic loop guard (per run, part of the hash; design log H.7) |
| `VAD_DEVICE` | `cpu` | Keep `cpu` on every machine: identical chunk boundaries |
| `NORMALIZER` | `whisper-en-v1` | Text normalization for new scores (`basic-v1` was used before Part H) |
| `ASR_ENV_FILE` | `.env` | Which env file to read |

## Workflow: measure, export, compare

    # 1. baseline one model + settings over the dataset (one worker for any speed number)
    python scripts/run_baseline.py --model faster-whisper-tiny --worker-concurrency 1
    python scripts/report_baseline.py results/CPU/baseline_*.json

    # 2. export it (per file, keyed by LibriSpeech utterance ID) and commit the export
    python -m scripts.export_runs --model faster-whisper-tiny --machine mac-cpu --worker-concurrency 1

    # 3. compare any two exports, from either machine: paired bootstrap, 95% interval
    python -m scripts.compare_runs results/exports/A.jsonl.gz results/exports/B.jsonl.gz \
        --markdown results/comparisons/A_vs_B.md

    # re-score finished runs under another normalization (export first: this overwrites the scores)
    python -m scripts.evaluate --recompute --normalization whisper-en-v1 --model faster-whisper-tiny

Rules: compare WER only under one normalization; compare speed only at equal worker concurrency; claim a
difference only when the paired-bootstrap interval excludes zero.

## Dashboard and tracing

Open **http://localhost:8000/dashboard** while the API is running. It shows, side by side for up to three run
groups (from this database or from committed exports such as the RTX 3050 runs):

- **Live pipeline:** queue counts, runs per minute, seconds of work per stage every 10 s, a timeline of runs per
  worker process, and the latest finished runs. Updated every second (server-sent events).
- **Where the time goes:** self time per stage (prepare, chunk slicing, audio decode, log-mel features,
  encoder, language detection, decoder, scoring, database) and per-call p50 / p95.
- **Linked explorer:** latency vs chunks, latency vs duration, WER vs SNR, encoder vs decoder time. Select runs
  in one chart and they light up in all of them; click a run for its span timeline and transcript diff.
- **Data and model internals:** distributions of duration, chunks, padding, speech ratio, SNR and WER; WER
  against decoder confidence and compression ratio; median cost per call.
- **Company scenario:** upload one recording, enter company terms, and compare a baseline run with the same run
  plus `decoding.vocabulary` side by side. The two runs share one audio row. The dashboard's own JSON API stays
  read-only; this tab posts to `POST /scenarios/company` with the API key you enter, which is kept in the page.

Where the numbers come from:

- Every run attempt is traced (`app/observability/tracing.py`): each step is a timed span, nested, with what it
  processed (cache hit, frames, tokens, log-prob). Spans are stored in `stage_events` when the run finishes.
- faster-whisper's internals are timed by wrapping its own methods at model load (`instrument_model` in
  `app/pipeline/faster_whisper_wrapper.py`): audio decode, log-mel features, each encoder call, language
  detection, each decoder call. Inputs and outputs pass through unchanged.
- Audio features (`audio_features` table): level, clipping, speech ratio, estimated SNR, spectral centroid,
  chunks and padding. Computed the first time a file is processed, outside the measured latency. For files
  processed before tracing: `python -m scripts.extract_features --dataset librispeech-test-clean`.

After pulling: `alembic upgrade head` (migration 0006), then restart the API and the worker. Runs made before
this have no stage events; the dashboard shows them with coarse timings (prepare / inference / scoring).
The dashboard shows transcripts: set `DASHBOARD_TOKEN` (and open `/dashboard?token=...`) or
`DASHBOARD_ENABLED=false` on any machine others can reach.

## Precompute and preload

Work that depends only on the audio is done before a run asks for it; the run then finds it in the cache.

    python scripts/import_librispeech.py --source LibriSpeech/test-clean --precompute inline   # or: celery
    python -m scripts.measure_prepare --limit 300      # what preparing NEW audio costs (empty scratch cache)

- `--precompute` resamples, runs VAD, stores the chunk plan and computes audio features for every file of the
  dataset; what it cost per file is kept in `audio_features.extra["precompute"]`.
- `PRELOAD_MODELS=faster-whisper-tiny,faster-whisper-base` loads those models (and the VAD model) when each worker
  process starts, so no request pays the load. Works with prefork and with `--pool=solo`.
- `measure_prepare` never touches your cache: derived files go to a temporary directory, so every file is a miss.

## On-device Android (optional)

The phone runs the model; this machine selects audio, converts and scores it, persists the run rows and writes
the export. No API, Celery or CTranslate2 path is involved.

    export ANDROID_HOME=$HOME/Library/Android/sdk      # macOS; Linux: $HOME/Android/Sdk
    export PATH="$ANDROID_HOME/platform-tools:$PATH"
    scripts/build_android_whisper.sh
    python -m scripts.whisper_cpp_bench --target android --dataset librispeech-test-clean --limit 20

Runs persist by default when `--dataset` is used: one `TranscriptionRun` per file, with execution identity in
`profile.execution`. The export is the normal `results/exports/*.jsonl.gz` format, a projection of the same rows;
it stores the shared method `config` and `config_hash`, plus `execution` metadata (target, machine, threads, mode,
binary/device). `--no-persist` keeps an export-only run. `compare_runs.py` labels same-hash pairs as "same method,
different execution" and compares warm-batch RTF from metadata; cross-runtime pairs are not treated as hardware
comparisons. For a laptop control, use the same runner with `--target host`. Target, threads, adb, staging dir and
the whisper.cpp binary/model are machine defaults in `.env` (`EXECUTION_*`, `ANDROID_*`, `WHISPER_CPP_*`), like
`DEVICE`; flags override them.
Setup, the NDK/model downloads, metrics and caveats are in [docs/ANDROID.md](docs/ANDROID.md).

## Quick API check

    curl -H "X-API-Key: $KEY" -F file=@sample.wav -F model_version=faster-whisper-tiny localhost:8000/audio
    curl -H "X-API-Key: $KEY" localhost:8000/runs/<run_id>
    curl -H "X-API-Key: $KEY" localhost:8000/datasets/librispeech-test-clean/leaderboard

    # one upload, one Audio row, two runs: baseline and the same config with a vocabulary
    curl -H "X-API-Key: $KEY" -F file=@sample.wav \
        -F terms='["Kwikseal","RX-40","LOTO","PTW"]' -F mode=prompt \
        -F model_version=faster-whisper-tiny localhost:8000/scenarios/company

## Test

    pytest          # no model, torch or S3 server needed; S3 tests skip without one

## Layout

    app/api           routes, auth dependency, schemas (never touches storage/DB directly)
    app/services      submit_audio / get_status / get_result
    app/storage       StorageBackend interface: local disk and S3/MinIO
    app/db            SQLAlchemy models, repositories (status state machine, atomic claim)
    app/pipeline      ModelWrapper interface, stub and faster-whisper models, registry, Silero VAD,
                      derived cache, worker (with per-run profile), queues
    app/evaluation    WER/CER with versioned normalization (whisper_norm/ is vendored), leaderboard, summaries
    scripts           import, baseline, report, evaluate, export, import_export, compare, whisper_cpp_bench,
                      rotate_keys, recovery
    app/dashboard     dashboard page (static/index.html, ECharts vendored) and its read-only JSON API
    app/observability logging, /metrics, per-run tracing (tracing.py)
    docs              GPU setup and the on-device Android protocol
    migrations        Alembic (0001 to 0006)
    results           measured baselines, exports, comparisons (see results/README.md)

## Decisions made while implementing

- `list` on the storage interface is named `list_keys` (avoids shadowing the builtin).
- Duplicate uploads: every upload gets its own blob and audio row; `checksum` is indexed, not unique.
- Accepted formats: .wav .flac .ogg .mp3, validated by decoding the header with soundfile.
- Workers claim runs with an atomic `UPDATE ... WHERE status='queued'`, so duplicate or retried jobs are no-ops.
- `keys.json`, `.env` and `.env.gpu` are never committed (they hold API keys and database URLs).

## Part E: Celery + Redis and crash recovery
    docker compose up -d postgres redis
    alembic upgrade head                         # adds started_at / attempts / enqueued_at
    # .env: QUEUE_BACKEND=celery
    uvicorn app.main:factory --factory           # terminal 1 (API + recovery sweeper)
    celery -A app.celery_app worker --concurrency=4 --loglevel=info    # terminal 2 (add more terminals to scale)
    python -m scripts.recover                    # one manual sweep (--stuck-after 0 --queued-after 0 to force)

Reliability model (details in app/celery_app.py and app/pipeline/recovery.py):
- `acks_late` + `reject_on_worker_lost`: a message is acknowledged only when the task finishes.
- A crashed worker leaves its run in `processing`; the recovery sweep (API startup + every RECOVERY_INTERVAL_S) resets runs
  stuck longer than STUCK_AFTER_S back to `queued` and re-enqueues them. After MAX_ATTEMPTS the run is failed instead.
- `queued` runs not (re)enqueued for QUEUED_AFTER_S are re-published (covers a crash between DB commit and enqueue,
  or a broker that lost the message). Keep QUEUED_AFTER_S above your worst-case healthy queue wait, otherwise you
  publish harmless but wasteful duplicate messages.
- Duplicates are always safe: `claim()` and `complete()` are atomic, first writer wins.
- Invariants checked at startup: STUCK_AFTER_S and VISIBILITY_TIMEOUT_S must both exceed task soft + hard margin.

## Encoder-output cache

Whisper's encoder turns each 30 s window into a 1500 × width array (tiny 384, base 512). That array depends
only on the audio window and the model, not on beam size or other decoding options, so a sweep over decoding
configs, or a repeat request for the same file, can skip the encoder. With `ENCODER_CACHE=true` the worker keeps
these arrays in levels, checked top-down:

| level | what | admission | eviction |
|---|---|---|---|
| RAM | in-process LRU, `ENCODER_CACHE_RAM_MB` | on the window's 2nd request | least recently used |
| disk | `.npy` files in `ENCODER_CACHE_DIR`, `ENCODER_CACHE_DISK_MB` | always (write-through) | oldest first, down to 90% |
| object storage | `encoder/` prefix in the configured storage (`ENCODER_CACHE_OBJECT=true`) | always | none (shared across machines) |

A hit on a lower level is copied up. Keys hash the exact features and the model id (size, device, compute type,
CTranslate2 version), and arrays are stored as exact float32, so a hit gives the decoder the identical input and
the transcript cannot change. The cache is a machine setting and is not part of the config hash. Each request's
trace shows `cache.encoder` (with the level that answered) in place of `model.encode` on a hit.

Measure it on three access patterns (new audio, a decoding-config sweep, popular files under a small RAM level):

    python -m scripts.replay_cache --model faster-whisper-tiny --limit 100
    python -m scripts.replay_cache --model faster-whisper-base --limit 100 --ram-mb 64

## Company vocabulary

`decoding.vocabulary` gives the decoder a list of company terms (part of the config hash, so a run set records
exactly which terms it used):

    {"decoding": {"language": "en", "vocabulary": {"name": "field-maintenance", "mode": "prompt",
                                                   "terms": ["Kwikseal", "RX-40", "LOTO"]}}}

`prompt` gives the terms as Whisper's initial prompt, tokenized once per model and term list and reused for every
window (`vocab.prompt` in the trace); `hotwords` uses faster-whisper's hotwords. Whisper keeps only the last 223
prompt tokens, so `run_baseline` refuses a longer list. Test set and scoring: `vocab/README.md`.

    python scripts/run_baseline.py --model faster-whisper-tiny --dataset vocab-tts --worker-concurrency 1 \
        --config '{"chunking":{"pack_segments":true},"decoding":{"language":"en"}}' --vocab vocab/terms.csv
    python -m scripts.score_terms <export without vocabulary> <export with it> --terms vocab/terms.csv

### Company scenario tab

The dashboard tab is the one-upload version of that comparison. It submits the file once to
`POST /scenarios/company`; the service resolves both configs before storing the blob, creates one `Audio` row, and
creates two `TranscriptionRun` rows that differ only by `decoding.vocabulary`. Both runs go through the existing
queue and inference path. There is no new config field, no migration, and no second model wrapper.

- Terms are a comma/newline list in the UI and a JSON array on the API (1–64 characters each, unique
  case-insensitively, no commas). Mode, model, language and `pack_segments` match the benchmark controls.
- The page needs a write API key for the POST; it is held in the tab and sent only as `X-API-Key`. The dashboard's
  JSON endpoints remain read-only. Polling and run detail use the normal `/runs/{id}` endpoints.
- `prompt` is the benchmarked mode. `hotwords` is available but has no committed comparison yet.
- The cards highlight the terms in each transcript and count mentions. That is a visual check, not recall:
  recall needs a reference transcript. Add one in the form to score both runs with WER.
- If a prompt exceeds Whisper's 223-token limit, the API still queues the run (unlike `run_baseline.py`); the
  tab shows the `vocab_truncated` warning from the profile. Use `hotwords` or fewer terms.

The committed benchmark (`results/comparisons/vocab_tts_tiny.json`) used 418 TTS clips, `faster-whisper-tiny`,
CPU int8, `language=en`, `pack_segments=true`, prompt mode and 49 terms (25 company + 24 librispeech). All-term
recall went from 18.6% to 76.2% (+57.7 pp; 95% CI +52.6 to +62.8). The company group went from 22.2% to 81.9%
and the acronym pattern from 52.3% to 84.1%. `PTW` and `RX-40` were already 83.3% without the vocabulary and are
not individually significant; the significant acronym result is the aggregate pattern. False insertions went
from 0.00 to 0.48 per 100 clips, and WER on non-term clips did not change significantly.
