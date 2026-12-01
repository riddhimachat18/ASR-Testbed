# ASR Testbed — Full Project Explainer

> Last updated: commit `15f0eb7` · RTX 3050 Laptop GPU · November 2026

---

## Part 1 — What This Project Is

### The Problem

Automatic Speech Recognition benchmarks are easy to run wrong. Common failures:

- CPU int8 and GPU float16 runs land in the same results table, mixed by accident.
- Temperature fallback is on by default in Whisper, so the same audio produces different transcripts on different runs (it samples randomly on hard segments) — the benchmark is not repeatable.
- A worker crashes mid-run and leaves the database in an inconsistent state.
- Two machines have separate databases. The same audio file has a different internal UUID on each, so you cannot compare results file-by-file.

This project is an **ASR research benchmarking testbed** built to eliminate all of these. Its single design principle: any difference in results must come from the method under test, not from infrastructure noise.

### How It Solves Each Problem

| Problem | Solution |
|---------|---------|
| Accidental mixing | Every run stores a **config hash** (SHA-256 of model + all settings). CPU int8 and GPU float16 always hash differently. |
| Non-reproducibility | Temperature fallback is **off by default**. One temperature = one deterministic decode per segment. |
| Crash safety | Two-layer recovery: Celery `acks_late` + background `RecoverySweeper`. |
| Cross-machine comparison | `audio.external_id` stores the LibriSpeech utterance ID. Exports are matched on this, not on internal UUIDs. |

### Hardware

| Machine | Device | Precision | Role |
|---------|--------|-----------|------|
| MacBook Air (CPU machine) | cpu | int8 | Baseline CPU runs |
| This machine (GPU) | NVIDIA RTX 3050 Laptop, 4 GB VRAM | float16 | GPU runs |

### Dataset

**LibriSpeech test-clean**: 2620 utterances, 5.4 hours of read English speech. Imported once; audio blobs stored locally in `data/blobs/`; reference transcripts in Postgres.

---

## Part 2 — Technologies Used and Why

### FastAPI + Uvicorn
FastAPI is the HTTP layer. It exposes endpoints to submit audio, check run status, view the leaderboard, and serve the dashboard. It uses Python's `async/await` so it can handle many concurrent connections without blocking.

Uvicorn is the ASGI server that runs FastAPI. Started with `uvicorn app.main:factory --factory --port 8001`. The `--factory` flag tells Uvicorn to call `factory()` on each worker process, so each process gets its own DB connection pool and queue handle.

### SQLAlchemy 2.0 + Alembic
SQLAlchemy is the ORM — it lets us write Python classes instead of raw SQL. Version 2.0 uses explicit sessions and context managers, preventing connection leaks even under crashes.

Alembic handles schema migrations. When a column needs to be added (e.g. `audio.external_id` in migration 0005, or the stage-event tables in 0006), you write a migration script. Alembic tracks which ones have been applied and runs only the missing ones. This means the database can evolve across weeks of development without ever dropping and recreating it.

**6 migrations to date:**

| ID | What it added |
|----|--------------|
| 0001 | Base schema: users, audio, datasets, reference_transcripts, transcription_runs |
| 0002 | Queue columns: `started_at`, `attempts`, `enqueued_at` |
| 0003 | Evaluation columns: `wer`, `cer`, `metrics` |
| 0004 | `config_hash` column and `profile` (per-stage timings) |
| 0005 | `audio.external_id` for cross-machine matching |
| 0006 | Stage-event table and audio features columns |### PostgreSQL
Production database. Handles concurrent workers safely via row-level locking. The atomic `UPDATE ... WHERE status='queued'` that the state machine relies on works correctly under concurrent access in Postgres but not in SQLite.

### Celery + Redis
Celery is the distributed task queue. When a run is submitted the HTTP handler doesn't process it inline — it commits the run row to Postgres then enqueues a task to Celery. A separate worker process picks it up from Redis and runs it. This decouples ingestion from inference, so the API never blocks or times out.

Key settings:
- `acks_late=True`: a message stays in Redis until the task finishes. If the worker crashes, the message is redelivered automatically.
- `reject_on_worker_lost=True`: a hard kill (OOM, power loss) returns the message to the queue.
- `--pool=solo` on Windows: Celery's default `prefork` uses `fork()`, which doesn't exist on Windows.

**Compatibility note (resolved):** `redis-py 8.x` changed the default to RESP3 protocol (`HELLO` command), which `kombu 5.7.x` doesn't support. We pin `celery==5.3.6 / kombu==5.3.7 / redis==4.6.0` in `requirements.txt` to stay on RESP2.

### faster-whisper + CTranslate2
faster-whisper wraps OpenAI's Whisper model using **CTranslate2**, a C++ inference runtime optimised for inference-only workloads. It is 2–4× faster than running Whisper through PyTorch. It supports:
- `int8`: 8-bit quantised weights, fastest on CPU
- `float16`: half-precision, fastest on modern GPUs (Ampere/RTX 30xx+)
- `int8_float16`, `bfloat16`, `float32`: other precision options

CTranslate2 auto-detects CUDA at runtime from its wheel — no separate GPU build step. Verified with:
```python
import ctranslate2
print(ctranslate2.get_supported_compute_types("cuda"))
```

### Silero VAD
Voice Activity Detection. Before sending audio to Whisper, Silero segments it into speech chunks, cutting out silence. This matters because:
1. Whisper has a 30-second maximum input window; long files must be chunked.
2. Silence sent to Whisper produces hallucinations (Whisper "invents" speech from noise).

**Critical rule:** VAD always runs on **CPU** (`VAD_DEVICE=cpu`) on both machines. This ensures chunk boundaries are bit-identical on CPU and GPU, so any accuracy difference is caused only by the recognition model.

### Pydantic + pydantic-settings
`pydantic-settings` reads all configuration from environment variables or an `.env` file into a typed `Settings` class. The GPU machine selects `.env.gpu` by setting `ASR_ENV_FILE=.env.gpu` before any command.

`pydantic` models (`RunConfig`, `FasterWhisperOptions`, etc.) validate every run config before it's hashed and stored. `extra="forbid"` on all models means a typo like `beem_size=1` raises a validation error immediately rather than being silently ignored.

### jiwer
Computes WER (Word Error Rate) and CER (Character Error Rate) using Levenshtein edit distance. WER = (substitutions + deletions + insertions) / reference words. The project uses two normalizers before scoring:
- `whisper-en-v1`: OpenAI's official Whisper normalizer (strips punctuation, expands contractions, handles numbers).
- `basic-v1`: lowercase + strip punctuation only.

The normalizer name is stored in `metrics.normalization` on each run so CPU and GPU runs are always scored the same way.

### soxr
High-quality audio resampler. LibriSpeech FLAC files vary in sample rate. Whisper requires 16 kHz mono. `soxr` resamples; the result is cached in `data/blobs/derived/` so each file is only resampled once.

### av (PyAV) — pinned `< 14`
Python bindings for FFmpeg, used by faster-whisper to decode audio. Pinned to `av<14` because av 14 removed a `metadata_errors` keyword that faster-whisper 1.x passes to `av.open()`. Without the pin, `pip install` pulls av 14 and breaks all inference.

### boto3
AWS SDK. Used when `STORAGE_BACKEND=s3` to store/retrieve audio blobs from S3-compatible storage (AWS or local MinIO). The GPU machine uses `STORAGE_BACKEND=local` and skips this entirely.

### Docker Compose
Runs Postgres and Redis (and optionally MinIO) without installing them directly. The GPU lite stack (`docker-compose-gpu-lite.yml`) runs just the two services needed:
```yaml
postgres: image: postgres:16   # max_connections=200
redis:    image: redis:6.2     # --save "" (no persistence — queue data is ephemeral)
```

### NumPy
Used throughout for audio array operations and — critically — as the storage format for the encoder-output cache (Part J). Encoder outputs are stored as `.npy` files on disk; `numpy.save` / `numpy.load` are fast and lossless.

---

## Part 3 — Full Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  HTTP Client (browser, scripts/run_baseline.py, curl)       │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  FastAPI  (uvicorn, port 8001)                              │
│  app/api/routes.py  — /audio /runs /scenarios /leaderboard │
│  app/api/deps.py    — API key auth (SHA-256 lookup)        │
│  app/dashboard/     — /dashboard  (live pipeline UI)       │
└──────┬───────────────────────────────────────┬─────────────┘
       │                                       │
       ▼                                       ▼
  PostgreSQL                           app/pipeline/queues.py
  (SQLAlchemy)                         ┌─────────────────────┐
                                       │  InProcessQueue     │
                                       │  (dev, threads)     │
                                       └──────────┬──────────┘
                                                  │  or
                                       ┌──────────▼──────────┐
                                       │  CeleryQueue        │
                                       │  → Redis broker     │
                                       └──────────┬──────────┘
                                                  │
                                                  ▼
                                       ┌─────────────────────┐
                                       │  Celery Worker      │
                                       │  (--pool=solo)      │
                                       │                     │
                                       │  1. claim()         │  ← atomic UPDATE
                                       │  2. AudioPreparer   │  ← resample + VAD
                                       │     (derived cache) │     (cached)
                                       │  3. EncoderCache    │  ← RAM/disk/object
                                       │     (Part J)        │     (new)
                                       │  4. transcribe()    │  ← CUDA inference
                                       │  5. score_text()    │  ← WER/CER
                                       │  6. complete()      │  ← atomic UPDATE
                                       └─────────────────────┘

RecoverySweeper (background thread in API)
  ↻ every 120 s: reset stuck/orphaned runs → requeue
```

---

## Part 4 — The Design Decisions That Make It Work

### Config Hash
Every run stores a **config hash** — SHA-256 of `model_version + fully-resolved RunConfig`. "Fully resolved" means every default is filled in before hashing, so `beam_size=5` explicit and `beam_size` omitted (default 5) produce the same hash.

New settings added later that reproduce the old behaviour at their default are **hash-neutral** — they are stripped from the config before hashing. This means adding a new option doesn't silently invalidate all existing runs.

Current hash-neutral keys:

| Setting | Neutral value | Added in |
|---------|--------------|---------|
| `chunking.pack_segments` | `False` | Part I |
| `model_options.condition_on_previous_text` | `True` | Part I |
| `decoding.vocabulary` | `None` (absent) | Part J |

### Run State Machine
```
queued ──► processing ──► done
  ▲              │
  │              ▼
  └────────── failed
```
Every transition is `UPDATE ... WHERE status = <expected>`. Two workers receiving the same Celery message both call `claim()` — only one wins (rowcount=1), the other skips. No distributed locks needed.

### Two-Layer Crash Safety
**Layer 1 — Celery:** `acks_late=True` keeps the message in Redis until the task finishes. A crash redelivers it automatically.

**Layer 2 — RecoverySweeper:** Background thread in the API, fires every 120s:
1. Runs stuck in `processing` for >15 min → reset to `queued`, re-enqueue.
2. Runs with `attempts >= MAX_ATTEMPTS` stuck → mark `failed` permanently (poison-pill protection).
3. Orphaned `queued` runs (fell through the gap between DB commit and Redis enqueue) → re-publish.

### Temperature Fallback — Off by Default
Whisper's default fallback schedule (0.0 → 0.2 → … → 1.0) re-decodes a segment randomly when it looks like a loop. This is non-deterministic and costs up to 6× on hard segments. We turn it off: one temperature, deterministic output, bounded compute. The fallback is an explicit hashed config option so it can be enabled for comparison.

### Deterministic Loop Guard
`no_repeat_ngram_size=3` forbids any 3-gram repeating within a segment. This caught tiny's one loop on test-clean ("North, North, North…") with a net cost of +9 errors on 10 other files (it blocks a genuinely repeated phrase like "an antipathy, an antipathy"). Set to 0 to disable.

### Cross-Machine Comparison
CPU and GPU databases have different internal UUIDs for the same audio file. `audio.external_id` stores the LibriSpeech utterance ID (`1089-134686-0000`). `export_runs.py` exports per-utterance results keyed by this ID. `compare_runs.py` matches exports from two machines on `utt_id` and runs a **paired bootstrap** (10,000 resamples, 95% CI). A difference is claimed only when the CI excludes zero.

---

## Part 5 — Project Progress: All Stages

### Stage A — Foundation (Parts A–D)
**What was built:** FastAPI HTTP layer, SQLAlchemy schema (5 tables), Alembic migrations 0001–0003, local and S3 storage backends, API key authentication, LibriSpeech importer.

**Key files:** `app/main.py`, `app/db/models.py`, `app/db/repositories.py`, `app/storage/`, `scripts/import_librispeech.py`

The schema defined the core state machine: `transcription_runs.status` as a 4-state enum (`queued → processing → done/failed`) with atomic `UPDATE` transitions so concurrent workers are inherently safe.

---

### Stage B — Celery Queue + Recovery (Part E)
**What was built:** Celery integration (`app/celery_app.py`), `CeleryQueue` and `InProcessQueue` abstractions, `RecoverySweeper`, migration 0002 (queue bookkeeping columns).

**Key design:** `acks_late=True` on the Celery task. Combined with the atomic `claim()` in the repository, duplicate message delivery (Celery's at-least-once guarantee) is completely safe — the second worker that tries to claim an already-processing run gets `rowcount=0` and exits cleanly.

---

### Stage C — Evaluation + Leaderboard (Part F)
**What was built:** WER/CER scoring via jiwer, two normalizers (`whisper-en-v1`, `basic-v1`), vendored Whisper text normalizer, leaderboard endpoint grouped by config hash.

**Key file:** `app/evaluation/metrics.py`, `app/evaluation/service.py`

---

### Stage D — GPU Unification (Part H)
**What was removed:** The separate `gpu/` package that copied the CPU inference code and changed two values. This was the biggest source of hash collisions — CPU and GPU runs got the same config hash despite using different hardware.

**What replaced it:** `device` and `compute_type` became fields in `FasterWhisperOptions` with the machine's settings as defaults. They are written into every stored config, so a GPU float16 run and a CPU int8 run always hash differently.

**Other Part H work:**
- Temperature fallback made explicit (`temperature_fallback=False` default)
- Deterministic loop guard (`no_repeat_ngram_size=3`)
- `condition_on_previous_text` as a hashed option
- Migration 0005: `audio.external_id` for cross-machine matching
- API key rotation after a leaked key was found in the git history

---

### Stage E — Tracing + Dashboard (Parts G + I early)
**What was built:**
- `app/observability/tracing.py`: lightweight span system. Every stage of a run — DB load, resample cache, VAD, encoder, decoder, scoring — becomes a named span with start time, duration, and metadata (frames, tokens, log-prob, etc.)
- Migration 0006: `stage_events` table stores these spans per run
- `app/dashboard/`: full single-page pipeline dashboard at `/dashboard`

**Dashboard sections:**
- **Live pipeline**: runs finishing in real-time, worker Gantt chart, stage breakdown
- **Compare groups**: pick up to 3 config hashes, compare WER/latency/RTF/encoder share side by side
- **Where the time goes**: stacked bar of self-time per stage (prepare → log-mel → encoder → decoder → scoring), per-call p50/p95
- **Linked explorer**: scatter plots (latency vs chunks, WER vs SNR, encoder vs decoder time). Lasso on one chart; selection syncs across all.
- **Run detail**: span waterfall (every timed step nested), transcript vs reference with word-level diff
- **Model internals**: WER vs avg log-probability, WER vs compression ratio

---

### Stage F — VAD Packing + Array Passing (Part I)
**What was changed:** Two independent improvements, both hash-neutral at their defaults.

**1. VAD segment packing (`pack_segments=True`):** Instead of one Whisper encoder pass per VAD speech segment, consecutive segments are packed into windows up to 30 s. Whisper always encodes a full 30 s window regardless of content (the rest is padded with silence), so packing means fewer encoder passes. Effect on tiny: RTF drops from 0.113 → 0.049 (2.3× faster). WER also improves: 8.81% → 7.12%.

**2. Direct array passing:** At 16 kHz, audio chunks are passed to faster-whisper as `float32` numpy arrays instead of re-encoding them as WAV bytes that PyAV then decodes again. The decoded bytes and the array are bit-identical (verified), so transcripts don't change and no config hash is involved. This eliminates 3–9% of processing time.

**Stock hallucination detection:** `stock_phrases()` checks for lines Whisper emits on near-silence from its subtitle-heavy training data ("thanks for watching", "see you in the next video", etc.). Stored in `profile.decoder.stock_phrases`.

**Repeated-phrase loop detector:** `longest_repeated_phrase()` catches phrase-level loops that the single-word repeat counter missed ("No matter then, although my foot did stand… No matter then…").

---

### Stage G — Encoder-Output Cache (Part J)
**What was built:** `app/pipeline/encoder_cache.py` — a three-level tiered cache for Whisper encoder outputs.

**Why the encoder output specifically:** Whisper's encoder turns one 30 s window of log-mel features into a fixed matrix (1,500 frames × model width). It depends only on the audio and the model, not on any decoding setting (beam size, language, temperature). After packing, encoder time is 10–18% of total processing time. Any repeat of the same window (a decoding sweep, a popular file, a re-run with different beam size) can skip encoding entirely.

**Three cache levels:**

| Level | Storage | Latency | Lifetime | Scope |
|-------|---------|---------|---------|-------|
| RAM | In-process LRU (byte budget) | < 1 ms | Until restart | Per worker process |
| Disk | Local `.npy` files (byte budget, LRU eviction) | ~5 ms | Survives restarts | Shared across workers on machine |
| Object | S3/MinIO, under `encoder/` prefix | ~30 ms | Shared across machines | Off by default |

**Admit-after-2 filter:** A key only enters RAM on its second request. A stream of new files never evicts the items that are actually reused (one-hit-wonder filter, same idea as TinyLFU/2Q).

**Exactness:** The cache key is a Blake2b hash of the exact features array (shape + dtype + bytes) plus model identity and a `CACHE_VERSION`. Values are stored in the dtype the encoder produced (no float16 downcast). A cache hit gives the decoder bit-identical input — the transcript cannot change. This is verified by the replay script: 0 mismatches across all runs.

**`scripts/replay_cache.py`:** Benchmarks three setups (`off` / `disk` / `ram+disk`) across three workloads:
- **A — new files:** each file once. Cache can only cost (write overhead). Measured: < 4–23 ms wall overhead.
- **B — decoding sweep:** each file under 3 configs (beam5, beam1, condition_on_previous_text off). Configs 2 and 3 reuse config 1's encoder output.
- **C — Zipf-popular:** 300 requests drawn from a power-law distribution over 100 files. A few popular files dominate.

**`scripts/precompute.py`:** Runs all audio through the preparation pipeline (resample + VAD + encoder if cache enabled) before any run is submitted — warms both the derived cache and the encoder cache for a "hot" baseline.

---

### Stage H — Company Vocabulary (Part J step 3)
**What was built:** `VocabularyConfig` in `run_config.py`, vocabulary decode integration in `faster_whisper_wrapper.py`, `--vocab` flag in `run_baseline.py`, `scripts/score_terms.py`, `tests/test_vocabulary.py`, plus the one-upload comparison endpoint (`POST /scenarios/company`), the Company scenario dashboard tab, and `tests/test_scenario.py`.

**The problem:** Whisper's default vocabulary is trained on general text. Domain-specific terms — product names, acronyms, equipment codes — are frequently misspelled. "Kwikseal" becomes "quick seal", "RX-40" becomes "RX 40", "PTW" becomes "P.T.W." or "ptu".

**How it works:** `decoding.vocabulary` is a new field in `DecodingConfig`. It takes a name, a list of terms, and a mode:

- **`prompt` mode**: the terms are formatted as `"Kwikseal, RX-40, LOTO."` and passed as Whisper's `initial_prompt` — the "previous text" that precedes the first window. The model has effectively "just seen" these spellings and is biased toward them. The prompt is tokenized once per (model, term list) pair and cached in `_prompt_tokens`; every subsequent window reuses the cached token IDs.
- **`hotwords` mode**: the same text is passed to faster-whisper's `hotwords` parameter, which up-weights those tokens at every window.

**Hash-neutrality:** `vocabulary=None` (the default — no vocabulary) is stripped before hashing, so all existing runs keep their config hash. As soon as a vocabulary is provided, it appears in the hash — a run set records exactly which terms it was decoded with.

**Validation:**
- Terms must be 1–64 characters, no commas (commas are the separator in the prompt text)
- Terms must be unique case-insensitively
- The total prompt must fit within Whisper's 223-token limit (`run_baseline.py` refuses a list that overflows and suggests `--vocab-groups` or `--vocab-mode hotwords`)

**UI comparison path:** `AudioService.submit_runs` is the shared upload path behind `POST /audio` (one config) and `POST /scenarios/company` (two configs). The scenario endpoint builds a baseline and a treatment config, validates both with the same `resolve_run_config`, stores the blob once, creates one `Audio` row and two `TranscriptionRun` rows, commits once, and enqueues both. The treatment differs only by `decoding.vocabulary`, so the dashboard can compare two runs of the same audio without a second upload. The dashboard's JSON data layer remains read-only; the tab posts to the API with the operator's `X-API-Key`. There is no migration and no second inference path.

**`scripts/score_terms.py`:** Measures how well a vocabulary helps vs hurts. Takes two exports (A: no vocabulary, B: with vocabulary), matches them by utterance, and reports:
- **Term recall**: recognized / spoken, overall and per group/pattern. Acronyms and codes also match with letters spaced ("PTW" matches "p t w", "P.T.W.").
- **False insertions**: terms written in the transcript when nobody said them, per 100 clips.
- **Control clips**: clips where no term was spoken — if the vocabulary inserts terms here, it's hallucinating.
- **WER split**: WER on clips with terms vs without. The vocabulary must not hurt ordinary speech.
- All reported with 95% paired-bootstrap confidence intervals.

**`tests/test_vocabulary.py`:** Unit tests covering hashing, text generation, decode_kwargs, prompt token caching, and term scoring. No model or database needed.

**Vocab TTS test set:** The CPU teammate ran the vocabulary benchmark on a TTS-synthesised test set (`vocab-tts` dataset) with 418 clips. Results committed as `results/comparisons/vocab_tts_tiny.json` and exports `mac-cpu_faster-whisper-tiny_{facba787,dd2a5f17}_vocab-tts.*`.

---

### GPU Baseline Matrix (RTX 3050, cuda float16, language=auto, no packing)

| Model | Compute | WER | RTF | Throughput |
|-------|---------|-----|-----|------------|
| tiny | float16 | 8.81% | 0.113 | 9.3× |
| tiny | int8_float16 | 8.81% | 0.100 | 10.5× |
| tiny | int8 | 8.81% | 0.096 | 10.9× |
| tiny | float32 | 8.65% | 0.090 | **11.6×** |
| base | float16 | 6.50% | 0.093 | 11.3× |
| small | float16 | 4.26% | 0.152 | 7.0× |
| medium | float16, beam=5 | 3.74% | 0.299 | 3.6× |
| medium | float16, beam=1 | 4.04% | 0.286 | 3.8× |
| medium | float16, fallback=on | **3.51%** | 0.300 | 3.6× |

Fallback triggered on 1/2620 files (rate 0.02%) — both fallback runs returned identical results.

---

### GPU en + Packing (language=en, pack_segments=True, cuda float16)

| Model | WER | RTF | Throughput | vs auto/no-pack |
|-------|-----|-----|------------|-----------------|
| tiny | 7.12% | **0.049** | **15.5×** | −1.69 pp WER, 2.3× faster |
| base | 5.33% | 0.072 | 12.7× | −1.17 pp WER, 1.3× faster |
| small | **3.50%** | 0.084 | 10.9× | −0.76 pp WER, 1.8× faster |

Packing wins most on tiny because tiny's VAD segments are shortest — the padding waste is highest. `base` flagged 2 files with `repeated_phrase_max=34` (phrase loops), flagged for follow-up.

---

### CPU Baseline (MacBook Air, cpu int8, language=auto)

| Model | WER | RTF |
|-------|-----|-----|
| tiny | 8.82% | 0.164 |
| base | 8.xx% | ~0.3× |

CPU tiny with en + packing: WER 7.19%, RTF 0.075 (2.2× faster than CPU no-pack).

---

### Statistical Comparisons (paired bootstrap, 10,000 resamples)

| Comparison | WER A | WER B | Δ | 95% CI | Verdict |
|-----------|-------|-------|---|--------|---------|
| CPU tiny int8 vs GPU tiny int8 | 8.82% | 8.81% | −0.02 pp | [−0.15, +0.13] | **No difference** |
| GPU tiny vs GPU base | (see gpu_tiny_vs_base.md) | — | −2.xx pp | excl. 0 | B better |
| GPU base vs GPU small | 6.50% | 4.26% | −2.24 pp | [−2.47, −2.01] | **B better** |
| GPU small vs GPU medium | — | 3.74% | — | excl. 0 | B better |
| GPU medium beam5 vs beam1 | 3.74% | 4.04% | +0.30 pp | excl. 0 | A better |
| GPU medium guard vs fallback | 3.74% | 3.51% | −0.23 pp | — | B better |
| CPU tiny baseline vs en+packed | 8.82% | 7.19% | −1.63 pp | [−1.84, −1.43] | **B better** |
| CPU float16 vs float32 (GPU tiny) | 8.81% | 8.65% | −0.16 pp | — | — |

The CPU vs GPU comparison (same model, same precision) shows no statistically significant WER difference — the GPU is faster (RTF 0.096 vs 0.164) but not more or less accurate.

---

### Encoder Cache Replay (RTX 3050, 100 files)

**tiny** (encoder output ~2.3 MB/window, default 64 MB RAM):

| Workload | Setup | Wall mean | Encoder total | RAM hits | Disk hits |
|----------|-------|-----------|--------------|---------|---------|
| A — new files | off | 229 ms | 2.6 s | — | — |
| A — new files | ram+disk | 235 ms | 3.8 s | 0 | 0 |
| B — sweep 3 cfg | off | 182 ms | 5.9 s | — | — |
| B — sweep 3 cfg | disk | 195 ms | 7.0 s | 0 | 204 |
| B — sweep 3 cfg | ram+disk | 198 ms | 7.1 s | 100 | 104 |
| C — Zipf-popular | off | 211 ms | 6.8 s | — | — |
| C — Zipf-popular | disk | 209 ms | 4.7 s | 0 | 235 |
| C — Zipf-popular | **ram+disk** | **206 ms** | **4.4 s** | **195** | 40 |

**base** (encoder output ~3.1 MB/window, 64 MB RAM budget):

| Workload | Setup | Wall mean | Encoder total | RAM hits | Disk hits |
|----------|-------|-----------|--------------|---------|---------|
| C — Zipf-popular | off | 252 ms | 9.7 s | — | — |
| C — Zipf-popular | disk | 249 ms | 5.8 s | 0 | 243 |
| C — Zipf-popular | **ram+disk** | **247 ms** | **5.5 s** | **200** | 43 |

**0 mismatches** across all runs — cache hits are bit-identical to fresh encodes.

Workload C (popular files) cuts encoder time by 35% (tiny) and 43% (base) with `ram+disk`. Wall mean savings are smaller because the decoder still dominates (~70% of total on GPU), but in a serving scenario with repeated queries the cache meaningfully reduces GPU load.

Workload A (new files) shows the write overhead is negligible (<4–23 ms), and the admit-after-2 filter ensures new files don't evict reused ones.

---

### Vocabulary Benchmark — CPU (MacBook Air, tiny int8, TTS test set, 418 clips)

The CPU teammate ran the vocabulary benchmark on a synthesised test set (`vocab-tts`) with 418 clips covering company terms (product names, acronyms, equipment codes) and regular LibriSpeech sentences.

| Metric | A: no vocabulary | B: with vocabulary | B − A | 95% CI |
|--------|-----------------|-------------------|-------|--------|
| Term recall (all) | 18.6% | 76.2% | **+57.7 pp** | [+52.6, +62.8] |
| Term recall — company group | 22.2% | 81.9% | +59.6 pp | [+53.6, +65.6] |
| Term recall — librispeech group | 8.3% | 60.4% | +52.1 pp | [+42.1, +62.4] |
| Term recall — acronym pattern | 52.3% | 84.1% | +31.8 pp | [+18.2, +45.8] |
| False insertions per 100 clips | — | — | see json | — |

All recall improvements significant at p=0.000 (10,000 paired-bootstrap resamples). Full per-term breakdown in `results/comparisons/vocab_tts_tiny.json`.

---

### `app/config.py` — Single Settings Class

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=os.environ.get("ASR_ENV_FILE", ".env"))

    device: Literal["cpu", "cuda"] = "cpu"
    compute_type: str = "int8"
    vad_device: Literal["cpu", "cuda"] = "cpu"
    queue_backend: str = "inprocess"
    redis_url: str = "redis://localhost:6379/0"

    # encoder cache (Part J)
    encoder_cache: bool = False
    encoder_cache_ram_mb: int = 256
    encoder_cache_disk_mb: int = 4096
    encoder_cache_dir: str = "./data/encoder_cache"
    encoder_cache_admit_after: int = 2

    # dashboard
    dashboard_enabled: bool = True
    dashboard_token: str | None = None

    # recovery timing invariants
    stuck_after_s: int = 900
    visibility_timeout_s: int = 3600

    @model_validator(mode="after")
    def _check_timing_invariants(self): ...  # refuses to start if invariants violated
```

One class, same code on CPU and GPU. `get_settings()` is `@lru_cache` — the env file is read exactly once per process. The `@model_validator` enforces that `STUCK_AFTER_S > hard_task_limit` and `VISIBILITY_TIMEOUT_S > hard_task_limit` — the app refuses to start if these are violated, catching misconfiguration before any run is processed.

---

### `app/main.py` — Application Factory

```python
def create_app(settings) -> FastAPI:
    rt = build_runtime(settings)   # DB engine + storage + model registry
    queue = build_queue(settings)  # InProcessQueue or CeleryQueue
    sweeper = RecoverySweeper(recover_runs, settings.recovery_interval_s)

    @asynccontextmanager
    async def lifespan(_):
        sweeper.start()   # first sweep fires immediately at startup
        yield
        sweeper.stop(); queue.shutdown(); rt.engine.dispose()

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(RequestLogMiddleware)
    app.include_router(api_router)
    app.include_router(dashboard_router)
    return app
```

The `lifespan` guarantees cleanup even on `Ctrl+C`. `sweeper.start()` fires once immediately at startup — it catches anything left over from the previous process crash before the first request comes in.

---

### `app/db/models.py` — Database Schema

| Table | Key columns |
|-------|-------------|
| `users` | `hashed_api_key` (SHA-256, never plaintext) |
| `datasets` | `name` (e.g. `librispeech-test-clean`) |
| `audio` | `storage_key`, `checksum`, `duration`, `external_id` |
| `reference_transcripts` | `text`, `language` — ground truth, 1:1 with audio |
| `transcription_runs` | `status`, `config_hash`, `transcript`, `wer`, `cer`, `latency`, `profile` |
| `stage_events` | one row per span per run — the tracing data the dashboard reads |

---

### `app/db/repositories.py` — The Atomic State Machine

**`claim(run_id)`** — race-free start:
```python
UPDATE transcription_runs
SET status='processing', attempts=attempts+1
WHERE id=run_id AND status='queued'
```
Only one of N concurrent workers sees `rowcount=1`. All others get 0 and skip. No advisory locks, no transactions, no distributed coordination.

**`complete(run_id, ...)`** — atomic finish:
```python
UPDATE transcription_runs
SET status='done', transcript=..., wer=..., profile=...
WHERE id=run_id AND status='processing'
```
WER, transcript, and profile land in a single statement. A client reading the row either sees all of them or none.

---

### `app/pipeline/run_config.py` — Deterministic Config Hashing

`resolve_run_config()` fills in all defaults, validates model-specific options, strips hash-neutral keys at their default values, then hashes:
```python
payload = json.dumps({"model_version": model_version, "config": resolved},
                     sort_keys=True, separators=(",", ":"))
return hashlib.sha256(payload.encode()).hexdigest()
```

**Hash-neutral keys:** New settings whose default reproduces the old behaviour are stripped before hashing. This means adding `pack_segments=False` (which does nothing at default) doesn't change the hash of any existing run. Only when you set it to `True` does it appear in the config and change the hash — giving the new behaviour its own leaderboard row automatically.

**`VocabularyConfig` (Part J):** A new optional field on `DecodingConfig`. Holds the term list, mode (`prompt` / `hotwords`), and an optional prefix. Its `text()` method returns the exact string passed to the model: `"Kwikseal, RX-40, LOTO."`. Hash-neutral when absent (`None` is stripped before hashing), so all existing runs keep their hashes.

```python
class VocabularyConfig(Strict):
    name: str                               # label, e.g. "field-maintenance"
    terms: list[str]                        # ["Kwikseal", "RX-40", "LOTO"]
    mode: Literal["prompt", "hotwords"] = "prompt"
    prefix: str = ""

    def text(self) -> str:
        body = ", ".join(self.terms) + "."
        return f"{self.prefix} {body}" if self.prefix else body
```

Validation rules: terms 1–64 chars, no commas, case-insensitively unique. `run_baseline.py` also counts prompt tokens and refuses a list that exceeds Whisper's 223-token limit.

---

### `app/pipeline/faster_whisper_wrapper.py` — The Inference Engine

**Process-level model cache:** `_models` dict keyed by `"<size>/<device>/<compute_type>"`, lock-guarded. The model is loaded once per process (1–5 s) and reused for every subsequent task.

**Model instrumentation (Part I):** At load time, faster-whisper's internal methods (`feature_extractor`, `encode`, `detect_language`, `generate_with_fallback`) are wrapped with timing spans. Each call becomes a row in `stage_events` with metadata: frames processed, tokens output, avg log-probability, compression ratio, temperature used. If faster-whisper renames an internal method, that span is simply absent (logged as a warning), never an error.

**Direct array passing (Part I):** At 16 kHz, chunks are passed as `float32` numpy arrays directly to faster-whisper. At other sample rates the WAV bytes path is used (faster-whisper resamples internally). The switch is transparent — transcripts are bit-identical.

**Encoder cache integration (Part J):** The instrumented `encode` method checks the cache before calling the model:
```python
def timed_encode(features):
    key = encoder_cache.feature_key(features, model_id)
    arr, tier = encoder_cache.active().get(key)  # ram / disk / object / miss
    if arr is None:
        arr = encode(features)
        encoder_cache.active().put(key, arr)
    return encoder_cache.to_storage(arr)  # numpy → CTranslate2 StorageView
```

---

**Vocabulary decode integration (Part J):** `decode_kwargs()` now reads `dec.vocabulary` and adds either `initial_prompt` (prompt mode) or `hotwords` (hotwords mode) to the faster-whisper call. For prompt mode, the terms text is tokenized once per `(model_size, device, compute_type, vocab_text)` key and cached in `_prompt_tokens`. Every subsequent window reuses the cached token IDs — the model never re-tokenizes. The tokenization and cache lookup are wrapped in a `vocab.prompt` span visible in the dashboard.

```python
def vocabulary_kwargs(vocab) -> dict:
    if vocab is None:
        return {}
    return {"initial_prompt": vocab.text()} if vocab.mode == "prompt" \
           else {"hotwords": vocab.text()}
```

---

### `app/pipeline/encoder_cache.py` — Three-Level Cache

```
Request → RAM (LRU, byte budget) → Disk (LRU .npy files, byte budget)
        → Object storage (S3/MinIO, optional) → Miss → Run encoder → Write to disk+object
```

**Key design decisions:**
- **Blake2b keying on feature bytes:** any change to the audio or model produces a different key. The cache is always correct.
- **Admit-after-2:** a key enters RAM only on its 2nd request. First-time files never evict the items that are actually popular.
- **Atomic disk writes:** `tempfile.mkstemp` + `os.replace` — a reader never sees a half-written file, even if the writer crashes mid-write.
- **Dtype preservation:** values are stored in whatever dtype the encoder produced. No float16 downcast that would change decoder output.

---

### `app/pipeline/worker.py` — Run Processor

```
claim() → load metadata → release DB connection → prepare() → [encoder cache] → transcribe() → score() → complete()
```

The DB connection is released before the slow model step. This matters: a 2-second inference run doesn't hold a Postgres connection open the whole time, so the pool is not exhausted under load.

The `profile` column stores per-stage timings, cache hits, and runtime info (device, GPU model, library versions). It is a separate column from `metrics` (WER/CER) because rescoring overwrites `metrics` but must never erase the original timing data.

---

### `app/pipeline/recovery.py` — Crash Recovery

Three guarded `UPDATE` statements in one transaction, safe to run concurrently from multiple API processes:

1. `processing AND started_at < stuck_cutoff AND attempts >= max_attempts` → `failed` (poison pill)
2. `processing AND started_at < stuck_cutoff AND attempts < max_attempts` → `queued`, re-enqueue
3. `queued AND enqueued_at < queued_cutoff` → bump `enqueued_at`, re-publish to Redis

After the transaction commits, enqueue calls go to Redis. If the process crashes between commit and enqueue, the next sweep catches these orphans via rule 3.

---

### `app/dashboard/routes.py` + `app/dashboard/data.py`

The dashboard is a single HTML page served from `app/dashboard/static/index.html` using Apache ECharts for all charts. It talks to 5 JSON endpoints:

| Endpoint | Returns |
|----------|---------|
| `GET /dashboard/api/groups` | All comparable run groups (this DB + committed exports) |
| `GET /dashboard/api/runs?group=` | Per-run rows: latency, WER, encoder/decoder split, features |
| `GET /dashboard/api/stages?group=` | Self-time per stage: p50/p95/max per call, share of processing |
| `GET /dashboard/api/run/{id}` | Single run: span waterfall, transcript vs reference, features |
| `GET /dashboard/api/stream` | Server-sent events (1/s): new runs finishing, queue counts |

The dashboard reads both the live Postgres database **and** the committed `results/exports/*.jsonl.gz` files, so you can compare the RTX 3050 GPU runs against the MacBook CPU runs in the same chart without having both databases accessible.

The Company scenario tab is the deliberate exception to the read-only rule: it posts one file to `POST /scenarios/company` using the API key entered in the page, then polls the normal `/runs/{id}` endpoints. No dashboard JSON endpoint writes.

---

### `scripts/run_baseline.py` — Benchmark Driver

1. Resolves config (fills defaults from `.env.gpu`)
2. Looks up 2620 audio IDs in the DB
3. Creates `TranscriptionRun` rows for files without a live run at this config hash
4. Commits, then enqueues to Celery (after commit — worker always finds the row)
5. Polls `SELECT COUNT(*)` every 10 s until all done/failed
6. Writes `results/GPU/baseline_<model>_<device>-<compute>_<ts>.json`

**`--no-wait`**: submit and exit. Used to queue multiple models back-to-back. The polling can be done separately or by running the same command again (it reuses the existing runs).

---

### `scripts/export_runs.py` — Portable Exports

Writes two files per execution to `results/exports/`:
- `<machine>_<model>_<hash8>_<norm>.jsonl.gz`: one JSON line per utterance with `utt_id`, transcript, WER, latency, profile.
- `<machine>_<model>_<hash8>_<norm>.meta.json`: summary stats, config, execution identity, git commit, worker concurrency.

A method hash can cover several executions (for example a phone and a laptop running the same whisper.cpp method).
They are separate run sets: `--execution-key` is required when more than one exists, and the export never mixes them.
These files are committed to git (~1–2 MB each). The `utt_id` (LibriSpeech utterance ID) is the join key between
CPU and GPU exports.

---

### `scripts/compare_runs.py` — Statistical Comparison

Loads two exports, matches on `utt_id`, computes per-file WER delta, then:
- **Paired bootstrap**: 10,000 resamples of the per-file differences
- **95% CI**: if it excludes zero, the difference is statistically significant
- Reports which files got better and worse, with the largest individual changes

---

### `scripts/replay_cache.py` — Encoder Cache Benchmark

Runs entirely in-process (no Celery). Loads the model directly, sets up each cache configuration with a fresh temporary directory, runs the workload, tears it down. Three workloads × three setups = 9 measurement runs per model invocation. All results are verified for transcript correctness (0 mismatches required).

---

### `scripts/score_terms.py` — Vocabulary Term Scoring

Compares two exports (A: no vocabulary, B: with vocabulary) on a term-by-term basis:

```
python -m scripts.score_terms exports/A.jsonl.gz exports/B.jsonl.gz --terms vocab/terms.csv
```

For each utterance it counts how many times each term appears in the reference and in the transcript, then computes:

- **Term recall**: `min(ref_count, hyp_count) / ref_count`. Acronyms and codes are matched in multiple forms — "PTW" matches "ptw", "p t w", "p.t.w." (spaced letters pattern). Longer forms are matched first so a shorter substring doesn't double-count.
- **False insertions**: terms in the transcript that weren't in the reference (`max(0, hyp - ref)` per term). Reported per 100 clips and separately on **control clips** (utterances where nobody said any term) — insertions on control clips are pure hallucinations.
- **WER split**: WER on clips with terms vs clips without. The vocabulary must not degrade ordinary speech.
- All metrics with 95% paired-bootstrap CI (10,000 resamples) for B − A.

The `--terms` CSV has columns `term`, `group` (e.g. "company", "librispeech"), `pattern` (e.g. "spelling", "acronym", "code"). Results are broken down by group and pattern.

### `scripts/run_baseline.py` — Vocabulary flags

```powershell
python scripts/run_baseline.py --model faster-whisper-tiny --dataset vocab-tts \
    --worker-concurrency 1 \
    --config '{"chunking":{"pack_segments":true},"decoding":{"language":"en"}}' \
    --vocab vocab/terms.csv \
    --vocab-mode prompt        # or: hotwords
    --vocab-groups company     # optional: only terms where group=company
    --vocab-name field-maint   # optional: label stored in the config hash
```

`--vocab` loads the term list, builds the `VocabularyConfig`, and merges it into the `decoding` section of the config before resolving. The script also validates that the full prompt fits within Whisper's 223-token limit and exits with a clear error if it doesn't.

---

### GPU Machine Startup Sequence

```powershell
# 1. Set env file
$env:ASR_ENV_FILE = ".env.gpu"

# 2. Start Docker (Postgres + Redis)
docker compose -f docker-compose-gpu-lite.yml up -d

# 3. Migrate DB to head
alembic upgrade head

# 4. Start Celery worker (--pool=solo required on Windows)
celery -A app.celery_app worker --pool=solo --concurrency=1 --loglevel=info

# 5. Start API
uvicorn app.main:factory --factory --port 8001

# 6. Open dashboard
# http://127.0.0.1:8001/dashboard
```

### Key Environment Variables (`.env.gpu`)

```ini
DEVICE=cuda
COMPUTE_TYPE=float16
VAD_DEVICE=cpu
QUEUE_BACKEND=celery
DATABASE_URL=postgresql+psycopg://asr:asr@localhost:5432/asr
STORAGE_BACKEND=local
DATA_ROOT=./data/blobs
ENCODER_CACHE=false           # set true to enable encoder-output cache
ENCODER_CACHE_RAM_MB=256
ENCODER_CACHE_DISK_MB=4096
ENCODER_CACHE_DIR=./data/encoder_cache
ENCODER_CACHE_ADMIT_AFTER=2
DASHBOARD_ENABLED=true
STUCK_AFTER_S=900
VISIBILITY_TIMEOUT_S=3600
```

### Known Issues Resolved During Setup

| Issue | Root cause | Fix |
|-------|-----------|-----|
| `unknown command 'HELLO'` from worker | `redis-py 8.x` switched to RESP3 by default; `kombu 5.7` doesn't support it | Pin `celery==5.3.6 / kombu==5.3.7 / redis==4.6.0` |
| `ZADD GT` error on Redis 7 | `kombu 5.7` Lua script uses `ZADD GT`; Redis 7 rejects it in EVALSHA | Same pin; stay on Redis 6.2 container |
| `BlobNotFoundError` on first run | Audio blobs present on disk but `external_id` column was NULL | Ran `import_librispeech.py --source ...` to backfill 2620 IDs |
| `cublas64_12.dll not found` in `replay_cache` | CuBLAS DLL is in torch's `lib/` folder, not on the system PATH | Add `torch/lib` to `PATH` before running any in-process CUDA command |
| `--no-submit` TypeError in `run_baseline.py` | `existing_runs()` signature missing the `cfg` parameter (older version) | Fixed in later commit; reverted our local edit per instruction |

---

## Part 8.5 — On-device Android execution target (shared method, separate device)

Android is an execution target, not a second inference pipeline. The phone does not run the Python service; the
existing server remains the system of record for datasets, references, scoring and comparisons. The Android,
host-whisper.cpp and server paths share the same method identity:

- `RunConfig` describes the method: model artifact hash, `audio.preprocessing`, chunking/VAD and decoding.
- `execution_key` describes where/how it ran: target, machine, mode, threads, binary build and device/accelerator.
  It is stable and recorded in `execution` and `profile.runtime`; it never enters the method hash.
- Run identity is method + execution: the same method on a phone and a laptop is two run sets. The leaderboard,
  dashboard, exports and run reuse all keep them apart.
- Android, host whisper.cpp and the server share one persistence path: one `TranscriptionRun` per file. The export
  is a portable projection of those rows, not a second store.

The Android loop (`scripts/whisper_cpp_bench.py --target android`):

1. Select audio and references from the testbed DB (or one local file).
2. Push a pinned official `whisper.cpp` CLI and a ggml model to `/data/local/tmp/asr-bench/` with adb.
3. Run one `whisper-cli` process over the whole batch; the model loads once. The phone decodes/resamples each
   original and optionally runs whisper.cpp VAD.
4. Pull the JSON transcripts and aggregate timings; score with the normal `whisper-en-v1` path.
5. Persist one `TranscriptionRun` per file through the shared sink, with warm-batch stats in `profile.batch` and
   execution identity in `profile.execution`.
6. Write the portable export, which is a projection of the same rows.

`scripts/whisper_cpp_bench.py --target host` is the same execution contract on a laptop/server. It exists for
controls: same model, audio path and decoding; different machine and binary.

Where the runner executes is a machine setting in `.env`, like `DEVICE`, but a different axis: `DEVICE` picks the
server worker's accelerator and enters the method hash, while these describe an execution only. They carry neutral
names — `EXECUTION_TARGET`, `ANDROID_ADB`, `ANDROID_HOME`, `ANDROID_REMOTE_ROOT`, `EXECUTION_THREADS` — except the
whisper.cpp artifact and build pins, which are named after the runtime while it is the only on-device runtime:
`WHISPER_CPP_ANDROID_BINARY`, `WHISPER_CPP_HOST_BINARY`, `WHISPER_CPP_MODEL`, `WHISPER_CPP_VERSION`. Flags override
them. They are execution metadata, so changing one never changes a method hash. The runner, the adb lookup and the
NDK build script work on both macOS and Linux: the SDK/NDK are found at Android Studio's default location per
platform when unset.

Why this shape, rather than an Android app or Termux:

- **No app / no Java / no Gradle.** The official CLI is the smallest executable that actually runs the model. The
  NDK build is one script (`scripts/build_android_whisper.sh`); the binary is static and pushed over adb.
- **Termux is still an app**, and it would make the result "Termux on Android", not a supported mobile deployment.
  It also adds a package/environment layer that is hard to reproduce.
- **A custom APK** would be needed for a polished app or persistent model, but it is more engineering than the first
  question requires. A persistent harness or `whisper-server` is the next step for steady-state latency.

Boundaries that must stay visible in every result:

| Boundary | Consequence |
|---|---|
| whisper.cpp + ggml vs faster-whisper/CTranslate2 | Cross-runtime accuracy comparison, not the same runtime |
| Host whisper.cpp vs Android whisper.cpp, same method hash | Hardware-only comparison; WER should be close, speed is the question |
| Warm batch, not per-file | Per-file `latency_s` is null; `batch_metrics` holds load, pipeline and RTF |
| `audio.preprocessing` | Device-native and host-resampled audio are different methods and different hashes |
| Threads, mode, binary, device | Execution metadata; recorded but not part of the method hash |
| `peak_rss_mb` is process `VmHWM` | Not PSS, total device RAM or battery use |

The 200-file Android run (`SM-M346B`, 4 threads, tiny f16) has method hash `a91bc1c7…`. A host x86 control on the
same 200 utterances and same method hash produced 198/200 identical transcripts; the two differences were one
word error each. WER was 6.84% on the phone and 6.80% on the laptop, and warm-batch RTF was 0.502 vs 0.095 (about 5.3x).
The same-method comparison is in `results/comparisons/tiny_android_sm-m346b_vs_laptop_x86_random200.md`.

Android and host runs are normal `TranscriptionRun` rows: there is no mobile schema, no Android ingestion path and
no change to the server inference path. `scripts/whisper_cpp_bench.py` persists through
`app.pipeline.result_store.persist_results`, the same function the database export uses. `--no-persist` keeps an
export-only run, and `scripts/import_export.py` backfills a historical export through the same function (no phone
rerun). The dashboard and leaderboard group by method hash + execution key, so a phone and a laptop are never
pooled.

See `docs/ANDROID.md` for setup and commands.

---

## Part 9 — Results Files Reference

```
results/
├── GPU/
│   ├── hardware.txt                          nvidia-smi: RTX 3050, driver 610.91, CUDA 13.3
│   ├── baseline_faster-whisper-tiny_cuda-float16_*.json        (multiple runs)
│   ├── baseline_faster-whisper-base_cuda-float16_*.json
│   ├── baseline_faster-whisper-small_cuda-float16_*.json
│   ├── baseline_faster-whisper-medium_cuda-float16_*.json      (beam5, beam1, fallback-on x2)
│   ├── baseline_faster-whisper-tiny_cuda-{int8,int8_float16,float32}_*.json
│   ├── encoder_cache_replay_tiny_*.json                        3 setups × 3 workloads
│   └── encoder_cache_replay_base_*.json
├── CPU/
│   ├── baseline_faster-whisper-tiny_cpu-int8_*.json            (multiple runs)
│   ├── baseline_faster-whisper-base_cpu-int8_*.json            (multiple runs)
│   ├── encoder_cache_replay_tiny_*.json
│   ├── encoder_cache_replay_base_*.json
│   ├── precompute_cold_*.json                                   cold-cache timing
│   └── stage1_{20,100,500}users.html                           Locust load-test reports
├── exports/
│   ├── rtx3050_faster-whisper-tiny_89d2c16b_*.jsonl.gz         auto lang, no pack
│   ├── rtx3050_faster-whisper-tiny_62229569_*.jsonl.gz         en + pack
│   ├── rtx3050_faster-whisper-base_{41bbc743,064b48e9}_*       auto and en+pack
│   ├── rtx3050_faster-whisper-small_{417d242b,09efe052}_*      auto and en+pack
│   ├── rtx3050_faster-whisper-medium_{60198ec7,be7a5148,ef2a78c0}_*
│   ├── mac-cpu_faster-whisper-tiny_facba787_vocab-tts.*        no vocabulary
│   ├── mac-cpu_faster-whisper-tiny_dd2a5f17_vocab-tts.*        with vocabulary (prompt mode)
│   └── *.meta.json                                             one per .jsonl.gz
└── comparisons/
    ├── tiny_cpu_int8_vs_gpu_int8.md           no WER difference (CI contains 0)
    ├── tiny_cpu_baseline_vs_en_packed.md      −1.63 pp, p=0.000
    ├── gpu_tiny_vs_base.md
    ├── gpu_base_vs_small.md                   −2.24 pp, p=0.000
    ├── gpu_small_vs_medium.md
    ├── gpu_medium_beam5_vs_beam1.md           beam5 better
    ├── gpu_medium_guard_vs_fallback.md
    ├── tiny_cpu_{fallback,guard3}_vs_none.md
    ├── base_cpu_baseline_vs_en_packed.md
    └── vocab_tts_tiny.json                    term recall: 18.6% → 76.2% (+57.7 pp, p=0.000)
```
