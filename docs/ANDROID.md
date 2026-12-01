# On-device Android ASR

Android is an **execution target for the same method contract**, not a second pipeline. The phone runs the
model; this machine selects audio and references, stages files, scores transcripts, persists the run rows and
writes the export. There is no Android Studio project, APK, Termux install, API call or database migration. The
runner is `scripts/whisper_cpp_bench.py`: `--target android` uses adb, `--target host` is the local control.

The method is the shared `RunConfig`: model artifact hash, audio preprocessing path, chunking/VAD settings and
decoding settings are resolved exactly as on the server and produce one `config_hash`. Device model, thread count,
warm/cold mode and binary build are **execution metadata**; they are recorded in `execution` and
`profile.runtime` but do not change the method hash. That is what makes the phone and a laptop/server result
directly comparable when the method is the same.

By default, the runner pushes the official `whisper.cpp` CLI, model, and original audio to
`/data/local/tmp/asr-bench/` with `adb`, then runs one `whisper-cli` process over the batch. The model is loaded
once; whisper.cpp decodes/resamples each file on the phone. Optional VAD also runs on the phone. The host pulls
transcripts and scores them with the same versioned normalization as server runs (`whisper-en-v1` by default).

## Why this shape

`whisper.cpp` is a plain C/C++ implementation with an official CLI and Android NDK support. That makes it the
smallest credible on-device path: one binary, one model file, no app package. The server's
faster-whisper/CTranslate2 worker is not used. Android vs faster-whisper is a cross-runtime comparison; Android vs
a host whisper.cpp run with the same method hash is a hardware-only comparison.

The default `warm-batch` mode measures a persistent process, not per-file latency. Export metadata stores
batch-level CLI timings: model `load_s`, total CLI time, and `warm_pipeline_s` (CLI total minus model load).
`warm_pipeline_s` includes on-device audio loading/resampling, optional VAD, and transcription for the batch.
ADB staging and host-side scoring are outside that timer. Per-file WER/CER is recorded, but no per-file latency
is fabricated. `host_adb_wall_s` is a separate host-observed measure that includes ADB command overhead.

Use `--mode cold-per-file` only when measuring a fresh CLI/model start for every file. That mode records
per-file `latency_s` including model load. Do not mix its latency with warm-batch timings.

This is also not "mobile client" testing: opening the existing dashboard on the phone measures upload/network/UI,
while inference still runs on this machine. This page is about inference actually running on the phone.

## Prerequisites

- An arm64 Android phone, Android 9 (API 28) or newer, with Developer options and USB debugging enabled.
- A macOS or Linux host with Python environment, `ffmpeg`, CMake, and `git`.
- Android platform-tools (`adb`) and an Android NDK. The commands below install both under `$ANDROID_HOME`.
- A `ggml` Whisper model. `ggml-tiny.bin` is 75 MB and is the recommended first model.
- Optional: a whisper.cpp-compatible Silero VAD model (`ggml-silero-v6.2.0.bin`) for on-device VAD.

The runner records the binary SHA-256, model SHA-256, whisper.cpp version, build flags, thread count, device
model/build fingerprint, battery/thermal state and CPU frequencies where Android permits access. The model file
hash is part of the method; the binary hash, build, thread count and device are execution metadata. Some devices
hide CPU frequencies or battery current; unavailable readings remain empty. Do not compare results from different
execution values without saying so.

## Execution defaults (env)

Everything the runner needs to know about *where* it executes has a machine default in `.env`, so commands stay
short and a rerun repeats the same target, binary and thread count. A flag overrides the default for one call.

The names split on purpose: settings that describe an **execution** are runtime-neutral, settings that name the
**artifact or build** belong to whisper.cpp.

| Env var | Default | Flag |
|---|---|---|
| `EXECUTION_TARGET` | `android` | `--target` |
| `ANDROID_ADB` | `adb` on `PATH`, then `$ANDROID_HOME/platform-tools/adb` | `--adb` |
| `ANDROID_HOME` | `~/Library/Android/sdk` (macOS), `~/Android/Sdk` (Linux); `ANDROID_SDK_ROOT` is also read | — |
| `ANDROID_REMOTE_ROOT` | `/data/local/tmp/asr-bench` | — |
| `EXECUTION_THREADS` | `4` | `--threads` |
| `WHISPER_CPP_ANDROID_BINARY`, `WHISPER_CPP_HOST_BINARY` | `build/android/bin/whisper-cli`, `build/bin/whisper-cli` | `--binary` |
| `WHISPER_CPP_MODEL` | `data/models/ggml-tiny.bin` | `--model` |
| `WHISPER_CPP_VERSION` | `v1.9.6` | `--whisper-version` |

These are execution metadata: changing them never changes a method hash (the model file's SHA-256 does). Set them
once per machine, not per command. `DEVICE`/`COMPUTE_TYPE` are a different axis: they pick the server worker's
accelerator and *do* enter the method hash, so a phone target is never expressed as a `DEVICE` value.
`scripts/build_android_whisper.sh` reads the same `ANDROID_HOME`/`ANDROID_NDK`/`WHISPER_CPP_VERSION` variables.

## 1. Install adb

Android Studio already installs adb at the default path below; otherwise unpack platform-tools there.

```bash
export ANDROID_HOME="$HOME/Library/Android/sdk"      # Linux: "$HOME/Android/Sdk"
export PATH="$ANDROID_HOME/platform-tools:$PATH"
mkdir -p "$ANDROID_HOME"
curl -fL -o /tmp/platform-tools.zip \
  https://dl.google.com/android/repository/platform-tools-latest-darwin.zip   # Linux: ...-linux.zip
unzip -q /tmp/platform-tools.zip -d "$ANDROID_HOME"
adb version
```

Connect the phone by USB, choose **File transfer / Android Auto** if the charging-only prompt appears, then accept
the RSA debugging prompt:

```bash
adb devices -l
# serial   device product:... model:... device:...
```

Wireless debugging also works after pairing: `adb pair <ip>:<port>`, then `adb connect <ip>:<port>`.

## 2. Install an NDK and build the CLI

The build is pinned to `whisper.cpp` **v1.9.6**. NDK r28c is a known-good toolchain; r26+ should work.

```bash
curl -fL -o /tmp/android-ndk-r28c.zip \
  https://dl.google.com/android/repository/android-ndk-r28c-darwin.zip   # Linux: ...-linux.zip
unzip -q /tmp/android-ndk-r28c.zip -d "$ANDROID_HOME"
mkdir -p "$ANDROID_HOME/ndk"
ln -sfn ../android-ndk-r28c "$ANDROID_HOME/ndk/28.2.13676358"
export ANDROID_NDK="$ANDROID_HOME/ndk/28.2.13676358"

scripts/build_android_whisper.sh
# -> build/android/bin/whisper-cli
```

Without `ANDROID_NDK`, the script builds with the newest NDK under `$ANDROID_HOME/ndk/`.

The script builds a **static, portable arm64** binary: `BUILD_SHARED_LIBS=OFF`, `GGML_NATIVE=OFF`,
`GGML_OPENMP=OFF`, `ANDROID_PLATFORM=android-28`. `GGML_NATIVE=OFF` avoids compiling for the host CPU. The
trade-off is that it does not use optional phone-specific instructions such as dotprod; that keeps the binary
runnable across phones and makes the measurement reproducible. If you deliberately build a phone-specific
variant, set `GGML_CPU_ARM_ARCH` and record that in the result.

Only the CLI is needed; the Android example app is not used.

## 3. Download the model

The repo ignores `data/`, so the model stays local:

```bash
mkdir -p data/models
curl -fL -o data/models/ggml-tiny.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin
sha256sum data/models/ggml-tiny.bin      # macOS: shasum -a 256 data/models/ggml-tiny.bin
```

The copy downloaded while preparing this protocol was
`be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21`. Record the hash you use; the runner also
puts it in the export. `ggml-base.bin` is a larger option; quantized `ggml-*-q5_1.bin` files are smaller but are
a different model conversion and must be labeled as such.

## 4. Run on the phone

Start with the existing LibriSpeech subset so there are references and a server export to compare against:

```bash
python -m scripts.whisper_cpp_bench --target android \
  --dataset librispeech-test-clean --limit 20 \
  --binary build/android/bin/whisper-cli \
  --model data/models/ggml-tiny.bin \
  --threads 4 \
  --machine "android-$(adb shell getprop ro.product.model | tr -d '\r')"
```

The first run pushes the 27 MB binary, 75 MB model, and selected original audio files. The phone decodes and
resamples those originals. One `whisper-cli` process loads the model once and processes the files sequentially.
The result is:

```
results/exports/<machine>_whisper-cpp-tiny_<hash8>_whisper-en-v1.jsonl.gz
results/exports/<machine>_whisper-cpp-tiny_<hash8>_whisper-en-v1.meta.json
```

The JSONL format is the same one `scripts/export_runs.py` writes, so `scripts/compare_runs.py` and
`scripts/score_terms.py` can read it. The metadata separates `config` (the method), `execution` (the one execution
description: target, machine, mode, threads, binary and device), and `speed` (warm-batch aggregate scope).
`compare_runs.py` compares WER always, compares warm-batch pipeline/RTF when both exports have the same method
hash, and refuses per-run latency comparisons when worker concurrency is unknown or differs.

With `--dataset`, the run set is also written to the normal `transcription_runs` table: one row per file, execution
identity in `profile.execution`, warm-batch stats in `profile.batch`. The export is a projection of those rows. Use
`--no-persist` to keep an export-only run. A historical export can be backfilled through the same persistence
function once the dataset's audio and references are in the database:

```bash
python -m scripts.import_export \
  results/exports/android-sm-m346b_random200_whisper-cpp-tiny_a91bc1c7_whisper-en-v1.jsonl.gz
```

`--machine` is part of the execution identity, so keep it stable for a device (the default is `android-<model>`).
Adding a run label such as `random200` to it creates a different execution, which is correct only if you mean that.

To replay exactly the utterances in an existing export, pass `--utt-file` (one utterance ID per line) instead of
relying on `--limit` ordering. The same option exists with `--target host`.

The runner keeps the binary, model and audio in `/data/local/tmp/asr-bench` and skips a push when the SHA-256
already matches. Model, VAD-model and audio transfers happen before inference timing. Remove them when done:

```bash
adb shell rm -rf /data/local/tmp/asr-bench
```

For a one-file check (the Company scenario sample is already in `data/samples/`):

```bash
python -m scripts.whisper_cpp_bench --target android \
  --audio data/samples/company_scenario.wav \
  --reference "$(cat data/samples/company_scenario_reference.txt)" \
  --prompt "$(cat data/samples/company_scenario_terms.txt)" \
  --binary build/android/bin/whisper-cli \
  --model data/models/ggml-tiny.bin \
  --threads 4
```

`--prompt` is whisper.cpp's initial prompt. It is the closest equivalent to the server's `prompt` vocabulary
mode, not its `hotwords` mode, and it does not use faster-whisper's tokenization/truncation path. Treat this as a
mobile prompt experiment, not a reproduction of the committed vocabulary benchmark.

To enable on-device VAD, download a whisper.cpp-compatible VAD model and pass it to the runner:

```bash
build/android/whisper.cpp/models/download-vad-model.sh silero-v6.2.0
python -m scripts.whisper_cpp_bench --target android \
  --dataset librispeech-test-clean --limit 20 \
  --vad-model build/android/whisper.cpp/models/ggml-silero-v6.2.0.bin
```

VAD is off unless `--vad-model` is supplied. This is whisper.cpp's VAD implementation/model, not the server's
Python Silero path; record that distinction when interpreting results. Use `--host-resample` only for an
explicit host-preprocessed experiment; the preprocessing mode is included in the config hash.

## 5. Compare the same method on a laptop (hardware-only)

The host target resolves the same method config and writes the same export contract. It is the clean control
for a phone result: same model file hash, audio path, chunking/VAD and decoding; different machine and binary.
Build the pinned host whisper.cpp v1.9.6 CLI (the model is already in `data/models/ggml-tiny.bin`):

```bash
git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp.git build/host/whisper.cpp
cmake -S build/host/whisper.cpp -B build/host/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_BUILD_SERVER=OFF
cmake --build build/host/build --target whisper-cli --parallel
# -> build/host/build/bin/whisper-cli
```

```bash
# Use the phone export's utt_ids so both arms contain exactly the same files.
python - <<'PY'
import gzip, json
from pathlib import Path
src = "results/exports/android-sm-m346b_random200_whisper-cpp-tiny_a91bc1c7_whisper-en-v1.jsonl.gz"
with gzip.open(src, "rt") as f:
    utts = [json.loads(line)["utt_id"] for line in f]
Path("/tmp/android-utts.txt").write_text("\n".join(utts) + "\n")
PY

python -m scripts.whisper_cpp_bench --target host \
  --dataset librispeech-test-clean --utt-file /tmp/android-utts.txt --limit 200 \
  --binary build/host/build/bin/whisper-cli \
  --model data/models/ggml-tiny.bin \
  --machine laptop-x86 --threads 4

python -m scripts.compare_runs \
  results/exports/android-sm-m346b_random200_whisper-cpp-tiny_a91bc1c7_whisper-en-v1.jsonl.gz \
  results/exports/laptop-x86_whisper-cpp-tiny_a91bc1c7_whisper-en-v1.jsonl.gz
```

Both exports have method hash `a91bc1c7…`; `compare_runs.py` labels the pair "same method, different execution"
and compares the warm-batch pipeline/RTF from metadata. The recorded 200-file control:

| | Android SM-M346B | Laptop x86 |
|---|---|---|
| WER | 6.84% | 6.80% |
| Warm-batch pipeline | 765.6 s | 145.1 s |
| Warm-batch RTF | 0.502 | 0.095 |

198/200 transcripts are identical; the two differences are one word error each. They are cross-build numeric
variation, not a config difference: the method hash is identical. Treat the WER difference as "no difference shown" unless a paired interval says otherwise; the
`compare_runs.py` output for this pair gives B-A = -0.05 points, 95% interval [-0.12, +0.00], p = 0.282.
The speed difference is hardware and build (about 5.3x on this run), not a method change.

## 6. Compare with a server run

Export the server config you want to compare (the current LibriSpeech subset in the local DB is the
`faster-whisper-tiny` config with hash `89d2c16b...`):

```bash
python -m scripts.export_runs \
  --model faster-whisper-tiny --config-hash 89d2c16b --machine local-cpu

python -m scripts.compare_runs \
  results/exports/local-cpu_faster-whisper-tiny_89d2c16b_whisper-en-v1.jsonl.gz \
  results/exports/android-*_whisper-cpp-tiny_*_whisper-en-v1.jsonl.gz \
  --markdown results/comparisons/tiny_server_vs_android.md
```

Read that comparison as **WER on the same files under the same normalization**, not as a runtime comparison or
a controlled model comparison. The runtimes, model formats and audio preparation differ:

| | Server run | Android run |
|---|---|---|
| Runtime | faster-whisper / CTranslate2 | whisper.cpp |
| Model | CTranslate2 conversion, `int8` by default | ggml conversion, f16 tiny |
| Audio prep | server pipeline; resample/VAD/chunk plan may be cache hits | phone decodes/resamples; optional whisper.cpp VAD |
| Timing | per run: prepare + inference + score, excludes queue wait | warm batch: model load and aggregate pipeline reported separately |
| Speed comparison | at equal `worker_concurrency` | not compared across runtimes; use the host whisper.cpp control above for hardware |

If the goal is to compare model *accuracy*, convert the same checkpoint with the same precision on both sides;
that is a separate, larger project. This protocol answers "can this phone run the model, how fast, and what does
it output on the same test files?"

## Measurement rules

- Use the same audio, references and normalization on both sides. `compare_runs.py` refuses mixed normalizations.
- Keep `--threads` fixed within a comparison and record it. Thread count and execution mode are execution metadata,
  not part of the method hash; a same-method comparison with different threads is a hardware/execution comparison.
- Let the phone cool between thermal-sensitive runs. The export records `dumpsys battery` and
  `dumpsys thermalservice` before and after, plus CPU frequencies.
- `peak_rss_mb` is the CLI process's `VmHWM`, not PSS or total device RAM. It is useful for model-memory questions,
  not for "how much memory does the app use".
- In `warm-batch`, per-file `latency_s` is intentionally absent. `batch_metrics` in the metadata contains model
  load time, total CLI time, warm pipeline time/RTF, batch duration, and host-observed ADB wall time. This is
  aggregate batch data; compare it only with another warm-batch export of the same method, not with server
  per-run latency.
- In `cold-per-file`, `latency_s` is whisper-cli's per-file total including model load; `inference_s` subtracts
  the CLI-reported load time. Neither mode includes ADB staging or host-side scoring.
- A phone benchmark is not a battery benchmark. Battery level/temperature are context; a battery-life claim needs
  a controlled, longer run.

## Troubleshooting

**`no Android device in 'device' state`** — enable Developer options → USB debugging, reconnect, run
`adb devices -l`, and accept the RSA prompt on the phone. If the phone only charges, change the USB mode.

**`the phone could not execute whisper-cli`** — check:

```bash
adb shell ls -l /data/local/tmp/asr-bench/whisper-cli
adb shell /data/local/tmp/asr-bench/whisper-cli --version
```

`/data/local/tmp` execution is allowed for the adb shell on standard Android. Some OEM builds or device policies
block it; the fallback is a small APK/Termux wrapper, which is a different deployment path. Do not silently switch
to host inference for a "mobile" result.

**Killed / out of memory** — use `ggml-tiny` or a quantized model, close memory-heavy apps, and check
`getprop ro.product.cpu.abi` is `arm64-v8a`. The runner does not need root.

**Slow or throttled** — phones reduce clocks as they heat. Let the device cool, lower `--threads`, and record the
thermal state. Do not compare a cool first run with a hot tenth run without saying so.
