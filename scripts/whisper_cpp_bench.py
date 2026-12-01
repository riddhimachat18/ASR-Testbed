"""Run the shared whisper.cpp method on Android (adb) or on the local host.

One runner, two execution targets. `--target android` stages the original audio, model and whisper.cpp binary on
a connected phone and runs them there. `--target host` runs the same binary locally, for a hardware-only control.
Both targets resolve the same `RunConfig`/method hash, score with the same normalization, persist normal
`TranscriptionRun` rows (with `--dataset`) and write the same portable export.

    # phone: select audio/references from the testbed DB, one warm batch
    python -m scripts.whisper_cpp_bench --target android --dataset librispeech-test-clean --limit 20

    # laptop control over the same utterances and method
    python -m scripts.whisper_cpp_bench --target host --dataset librispeech-test-clean \
        --utt-file /tmp/android-utts.txt --machine laptop-x86

Execution defaults live in `.env` as `EXECUTION_*` / `ANDROID_*` (target, threads, adb, staging directory) and
`WHISPER_CPP_*` (binary, model file, pinned version), like every other machine setting; the flags below override
them. They are execution metadata, so changing them never changes a method hash. The runner and the NDK build
script work on macOS and Linux (`build_android_whisper.sh` finds the SDK/NDK in the same places).

`--machine` is part of the execution identity, so keep it stable for a given target. The portable result is the
usual `results/exports/*.jsonl.gz` plus its `.meta.json`, so `scripts.compare_runs` and `scripts.score_terms` can
use it. The method (`config`) is the shared `RunConfig`; execution metadata records whisper.cpp, the binary
hash/version, thread count, mode and device. A same-hash pair with a different execution is a hardware-only
comparison; a faster-whisper run is cross-runtime.

Warm-batch measurements are batch-level, not per-file latencies: `total_s` includes audio loading, resampling,
optional VAD, and transcription; `load_s` is model initialization; `warm_pipeline_s` is `total_s` minus model
initialization. Staging (adb or local file copy) and host-side scoring are excluded. `peak_rss_mb` is the process
HWM. `--mode cold-per-file` retains the earlier process-per-file measurement for Android cold-start comparisons;
the host target supports warm-batch only.

The model is ggml/f16 and the runtime is whisper.cpp, not CTranslate2. Accuracy and speed are therefore a
different runtime/model conversion; label and interpret them as such. See docs/ANDROID.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.pipeline.execution import attach_execution_key
from app.pipeline.export import export_rows, summary_rows, write_export

DEFAULT_BEAM_SIZE = 5
_NORM = re.compile(r"\s+")
_TIMING = re.compile(r"\b(load|sample|encode|decode|batchd|prompt|total)\s+time\s*=\s*([0-9.]+)\s*ms", re.I)
_FALLBACK = re.compile(r"fallbacks\s*=\s*(\d+)\s*p\s*/\s*(\d+)\s*h", re.I)
_TIMESTAMPED = re.compile(r"^\[[^\]]+\]\s+(.*)$")
SUPPORTED_AUDIO_SUFFIXES = {".flac", ".mp3", ".ogg", ".wav"}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def slug(text: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return out or "android"


def sdk_roots(settings) -> list[Path]:
    """Android SDK roots to search for adb: explicit, the older env alias, then the platform default install dir."""
    roots = [Path(settings.android_home)] if settings.android_home else []
    roots += [Path(value) for value in (os.environ.get("ANDROID_SDK_ROOT"),) if value]
    roots += [Path.home() / "Library/Android/sdk", Path.home() / "Android/Sdk"]  # macOS, Linux
    return roots


def default_adb(settings) -> str:
    """ANDROID_ADB, else adb on PATH, else the Android SDK's platform-tools (macOS or Linux layout)."""
    if settings.android_adb:
        return settings.android_adb
    candidates = [shutil.which("adb"), *[str(root / "platform-tools" / "adb") for root in sdk_roots(settings)]]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return "adb"


class AdbError(RuntimeError):
    pass


class Adb:
    """Thin wrapper that always targets one device when a serial is given."""

    def __init__(self, binary: str = "adb", serial: str | None = None, timeout: float = 900):
        self.binary = binary
        self.serial = serial
        self.timeout = timeout

    def _cmd(self, *args: str) -> list[str]:
        return [self.binary, *(["-s", self.serial] if self.serial else []), *args]

    def run(self, *args: str, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
        try:
            p = subprocess.run(self._cmd(*args), capture_output=True, text=True, errors="replace",
                               timeout=timeout or self.timeout)
        except FileNotFoundError as e:
            raise AdbError(f"adb not found: {self.binary}. Set --adb or ANDROID_HOME.") from e
        if check and p.returncode:
            raise AdbError(f"adb {' '.join(args)} failed ({p.returncode}): {(p.stderr or p.stdout).strip()}")
        return p

    def shell(self, command: str, check: bool = True, timeout: float | None = None) -> str:
        p = self.run("shell", command, check=check, timeout=timeout)
        return (p.stdout or "").replace("\r\n", "\n")

    def exec_out(self, command: str, check: bool = True, timeout: float | None = None) -> bytes:
        try:
            p = subprocess.run(self._cmd("exec-out", command), capture_output=True,
                               timeout=timeout or self.timeout)
        except FileNotFoundError as e:
            raise AdbError(f"adb not found: {self.binary}") from e
        if check and p.returncode:
            raise AdbError(f"adb exec-out {command!r} failed ({p.returncode}): "
                           f"{p.stderr.decode(errors='replace').strip()}")
        return p.stdout

    def push(self, local: str | Path, remote: str) -> None:
        self.run("push", str(local), remote)

    def devices(self) -> list[tuple[str, str]]:
        p = self.run("devices")
        out = []
        for line in p.stdout.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2:
                out.append((parts[0], parts[1]))
        return out


def select_device(adb: Adb) -> str:
    devices = adb.devices()
    if adb.serial:
        state = dict(devices).get(adb.serial)
        if state != "device":
            raise SystemExit(f"device {adb.serial!r} is {state or 'not connected'}; `adb devices -l` for details")
        return adb.serial
    ready = [serial for serial, state in devices if state == "device"]
    if not ready:
        raise SystemExit("no Android device in 'device' state. Connect USB, enable Developer options → USB "
                         "debugging, accept the RSA prompt, then rerun `adb devices`.")
    if len(ready) > 1:
        raise SystemExit(f"several devices connected ({', '.join(ready)}); choose one with --serial")
    adb.serial = ready[0]
    return ready[0]


def getprop(adb: Adb) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in adb.shell("getprop").splitlines():
        m = re.match(r"^\[([^\]]+)\]:\s*\[(.*)\]$", line)
        if m:
            props[m.group(1)] = m.group(2)
    return props


def parse_battery(text: str) -> dict:
    out: dict = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()
        if key == "level":
            try:
                out["level_pct"] = int(value)
            except ValueError:
                pass
        elif key == "temperature":
            try:
                t = float(value)
                out["temperature_c"] = round(t / 10 if t > 100 else t, 1)
            except ValueError:
                pass
        elif key == "status":
            try:
                out["status"] = int(value)
            except ValueError:
                pass
    return out


def parse_thermal(text: str) -> dict:
    out: dict = {}
    m = re.search(r"(?:Thermal Status|mStatus)[:=]\s*(\d+)", text)
    if m:
        out["status"] = int(m.group(1))
    m = re.search(r"mTemperature(?:s)?[^\n]*", text)
    if m:
        out["raw_temperature_line"] = m.group(0).strip()
    return out


def parse_freqs(text: str) -> dict[str, int]:
    freqs: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^(cpu\d+):\s*(\d+)$", line.strip())
        if m:
            freqs[m.group(1)] = int(m.group(2))
    return freqs


def device_state(adb: Adb) -> dict:
    battery = parse_battery(adb.shell("dumpsys battery", check=False))
    thermal_text = adb.shell("dumpsys thermalservice", check=False)
    freqs_text = adb.shell(
        "for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq; do "
        "[ -r \"$f\" ] || continue; n=${f%/scaling_cur_freq}; echo \"${n##*/}: $(cat \"$f\")\"; done", check=False)
    current = adb.shell("cat /sys/class/power_supply/battery/current_now 2>/dev/null || true", check=False).strip()
    return {
        "battery": battery,
        "thermal": parse_thermal(thermal_text),
        "thermal_raw": thermal_text.strip(),
        "cpu_freq_khz": parse_freqs(freqs_text),
        "battery_current_now_ua": int(current) if current.lstrip("-").isdigit() else None,
    }


def device_info(adb: Adb) -> dict:
    p = getprop(adb)
    cpuinfo = adb.shell("cat /proc/cpuinfo", check=False)
    meminfo = adb.shell("cat /proc/meminfo", check=False)
    mem_kb = None
    m = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.M)
    if m:
        mem_kb = int(m.group(1))
    hardware = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines()
                     if line.lower().startswith("hardware")), None)
    return {
        "manufacturer": p.get("ro.product.manufacturer"),
        "model": p.get("ro.product.model"),
        "device": p.get("ro.product.device"),
        "android_release": p.get("ro.build.version.release"),
        "sdk": p.get("ro.build.version.sdk"),
        "abi": p.get("ro.product.cpu.abi"),
        "soc_manufacturer": p.get("ro.soc.manufacturer"),
        "soc_model": p.get("ro.soc.model"),
        "hardware": hardware,
        "build_fingerprint": p.get("ro.build.fingerprint"),
        "mem_total_kb": mem_kb,
        "cpuinfo": cpuinfo.strip(),
    }


def parse_timings(text: str) -> dict[str, float]:
    """Seconds from whisper-cli's `whisper_print_timings` lines, with the CLI's own names."""
    out: dict[str, float] = {}
    for name, ms in _TIMING.findall(text):
        out[f"{name.lower()}_s"] = round(float(ms) / 1000.0, 6)
    m = _FALLBACK.search(text)
    if m:
        out["fallback_prompt"] = int(m.group(1))
        out["fallback_hits"] = int(m.group(2))
    return out


def parse_whisper_json(text: str) -> dict:
    """The `-oj` file: transcript text plus the model/runtime fields whisper.cpp recorded."""
    data = json.loads(text)
    segments = data.get("transcription") or []
    words = [(seg.get("text") or "").strip() for seg in segments]
    transcript = _NORM.sub(" ", " ".join(w for w in words if w)).strip()
    return {
        "transcript": transcript,
        "segments": len(segments),
        "language": (data.get("result") or {}).get("language"),
        "systeminfo": data.get("systeminfo"),
        "model": data.get("model") or {},
        "params": data.get("params") or {},
    }


def parse_stdout_transcript(text: str) -> str:
    """Fallback when a JSON file is missing: the `[00:00:00.000 --> ...] text` lines."""
    parts = []
    for line in text.splitlines():
        m = _TIMESTAMPED.match(line.strip())
        if m:
            parts.append(m.group(1).strip())
    return _NORM.sub(" ", " ".join(parts)).strip()


class DeviceRunError(RuntimeError):
    pass


def _shell_quote(value: str) -> str:
    return shlex.quote(value)


def bench_script(remote_root: str, audio_name: str, threads: int, beam_size: int, best_of: int,
                 language: str, temperature: float, fallback: bool, prompt: str | None,
                 vad_model: bool = False, vad_threshold: float = 0.5,
                 vad_min_speech_ms: int = 250, vad_min_silence_ms: int = 100,
                 vad_speech_pad_ms: int = 30, vad_overlap_s: float = 0.1) -> str:
    """One file in a fresh process; sample peak RSS while it runs."""
    args = [
        "./whisper-cli",
        "-m", "model.bin",
        "-f", f"audio/{audio_name}",
        "-t", str(threads),
        "-bs", str(beam_size),
        "-bo", str(best_of),
        "-tp", f"{temperature:g}",
        "-l", language,
        "-oj", "-of", "out",
    ]
    if not fallback:
        args.append("-nf")
    if prompt:
        args += ["--prompt", prompt]
    if vad_model:
        args += ["--vad", "-vm", "vad.bin", "-vt", f"{vad_threshold:g}",
                 "-vspd", str(vad_min_speech_ms), "-vsd", str(vad_min_silence_ms),
                 "-vp", str(vad_speech_pad_ms), "-vo", f"{vad_overlap_s:g}"]
    command = " ".join(_shell_quote(a) for a in args)
    return f"""cd {_shell_quote(remote_root)} || exit 1
rm -f out.json out.stdout out.stderr out.peak
{command} >out.stdout 2>out.stderr &
pid=$!
peak=0
while kill -0 "$pid" 2>/dev/null; do
  v=$(awk '/VmHWM/ {{print $2}}' /proc/$pid/status 2>/dev/null)
  if [ -n "$v" ] && [ "$v" -gt "$peak" ]; then peak=$v; fi
  sleep 0.05
done
wait "$pid"; rc=$?
echo "$peak" > out.peak
exit "$rc"
"""


def run_one(adb: Adb, remote_root: str, audio_name: str, *, threads: int, beam_size: int, best_of: int,
        language: str, temperature: float, fallback: bool, prompt: str | None,
        vad_model: bool = False, vad_threshold: float = 0.5,
        vad_min_speech_ms: int = 250, vad_min_silence_ms: int = 100,
        vad_speech_pad_ms: int = 30, vad_overlap_s: float = 0.1) -> dict:
    script = bench_script(remote_root, audio_name, threads, beam_size, best_of, language, temperature,
              fallback, prompt, vad_model, vad_threshold, vad_min_speech_ms,
              vad_min_silence_ms, vad_speech_pad_ms, vad_overlap_s)
    started = datetime.now(timezone.utc)
    wall_start = time.monotonic()
    p = adb.run("shell", script, check=False)
    wall_s = round(time.monotonic() - wall_start, 3)
    out_prefix = f"{remote_root}/out"

    def read_output(suffix: str) -> bytes:
        return adb.exec_out(f"cat {_shell_quote(out_prefix + suffix)}", check=False)

    stderr = read_output(".stderr").decode(errors="replace").replace("\r\n", "\n")
    stdout = read_output(".stdout").decode(errors="replace").replace("\r\n", "\n")
    raw_json = read_output(".json")
    peak_text = read_output(".peak").decode(errors="replace").strip()
    if p.returncode:
        raise DeviceRunError(f"whisper-cli exit {p.returncode}: {(stderr or stdout).strip()[-2000:]}")
    try:
        parsed = parse_whisper_json(raw_json.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        transcript = parse_stdout_transcript(stdout)
        if not transcript:
            raise DeviceRunError(f"could not read whisper-cli output ({e}); stderr: {stderr.strip()[-1000:]}")
        parsed = {"transcript": transcript, "segments": None, "language": None, "systeminfo": None,
                  "model": {}, "params": {}}
    timings = parse_timings(stderr)
    total = timings.get("total_s")
    load = timings.get("load_s")
    inference = None
    if total is not None:
        inference = round(max(0.0, total - (load or 0.0)), 6)
    peak_kb = int(peak_text) if peak_text.isdigit() and int(peak_text) > 0 else None
    return {
        "transcript": parsed["transcript"],
        "segments": parsed["segments"],
        "language": parsed["language"],
        "systeminfo": parsed["systeminfo"],
        "whisper_model": parsed["model"],
        "timings": timings,
        "load_s": load,
        "total_s": total,
        "inference_s": inference,
        "peak_rss_mb": round(peak_kb / 1024, 1) if peak_kb else None,
        "host_wall_s": wall_s,
        "started_at": started.isoformat(),
        "stderr": stderr,
    }


def run_local_batch(binary: Path, workdir: Path, rows: list[dict], args) -> tuple[list[dict], dict]:
    """Run one whisper-cli process over all inputs on this host, then read the per-file JSON outputs."""
    from scripts.android_batch import build_arguments

    args_text, output_names = build_arguments(rows, args, slug)
    (workdir / "args.txt").write_text(args_text, encoding="utf-8")
    out_dir = workdir / "out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir()
    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.monotonic()
    proc = subprocess.run([str(binary), "@args.txt"], cwd=workdir, capture_output=True, text=True)
    wall_s = round(time.monotonic() - wall_start, 3)
    timings = parse_timings(proc.stderr)
    results = []
    common = ("utt_id", "reference", "duration_s", "audio_checksum", "source")
    for row, output_name in zip(rows, output_names):
        raw = out_dir / f"{output_name}.json"
        if not raw.is_file():
            results.append({**{key: row[key] for key in common}, "status": "failed",
                            "error": f"whisper-cli produced no output (exit {proc.returncode})",
                            "started_at": started_at})
            continue
        try:
            parsed = parse_whisper_json(raw.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            results.append({**{key: row[key] for key in common}, "status": "failed",
                            "error": f"invalid whisper-cli JSON: {exc}", "started_at": started_at})
            continue
        results.append({**parsed, "whisper_model": parsed.get("model"),
                        **{key: row[key] for key in common}, "status": "done",
                        "mode": "warm-batch", "started_at": started_at})
    total_s, load_s = timings.get("total_s"), timings.get("load_s")
    warm_s = max(0.0, total_s - (load_s or 0.0)) if total_s is not None else None
    audio_s = sum(row["duration_s"] for row in rows)
    batch = {
        "mode": "warm-batch", "files": len(rows), "cli_exit_code": proc.returncode,
        "timings": timings, "load_s": load_s, "whisper_cli_total_s": total_s,
        "warm_pipeline_s": warm_s, "audio_duration_s": audio_s,
        "warm_pipeline_rtf": warm_s / audio_s if warm_s is not None and audio_s else None,
        "host_wall_s": wall_s, "peak_rss_mb": None, "started_at": started_at,
    }
    if proc.returncode and not any(r["status"] == "done" for r in results):
        raise SystemExit(f"whisper-cli failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
    return results, batch


def _ffmpeg_to_wav(data: bytes, out: Path) -> None:
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", "-f", "wav", str(out)], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f"ffmpeg could not convert audio: {p.stderr.decode(errors='replace').strip()}")


def _audio_duration(path: Path) -> float:
    import soundfile as sf
    return float(sf.info(str(path)).duration)


def prepare_dataset(dataset: str, limit: int | None, utts: Iterable[str] | None, workdir: Path,
                    *, host_resample: bool = False) -> list[dict]:
    """Pull audio and references from the testbed DB; preserve originals for on-device decoding by default."""
    from sqlalchemy import select

    from app.config import get_settings
    from app.db.models import Audio, Dataset, ReferenceTranscript
    from app.db.session import make_engine, make_session_factory
    from app.storage.factory import get_storage

    st = get_settings()
    sf = make_session_factory(make_engine(st.database_url))
    with sf() as s:
        ds = s.scalar(select(Dataset).where(Dataset.name == dataset))
        if ds is None:
            raise SystemExit(f"dataset {dataset!r} not found")
        q = (select(Audio, ReferenceTranscript.text)
             .join(ReferenceTranscript, ReferenceTranscript.audio_id == Audio.id)
             .where(Audio.dataset_id == ds.id, Audio.external_id.is_not(None))
             .order_by(Audio.external_id))
        if utts:
            q = q.where(Audio.external_id.in_(list(utts)))
        if limit:
            q = q.limit(limit)
        rows = s.execute(q).all()
        if not rows:
            raise SystemExit(f"no audio with references in {dataset!r}")
        storage = get_storage(st)
        out: list[dict] = []
        audio_dir = workdir / "audio"
        audio_dir.mkdir(parents=True)
        for index, (audio, reference) in enumerate(rows):
            suffix = Path(audio.storage_key).suffix.lower() or ".wav"
            if suffix not in SUPPORTED_AUDIO_SUFFIXES:
                raise SystemExit(f"unsupported Android audio extension {suffix!r} in {audio.storage_key}")
            name = f"{index:05d}_{slug(audio.external_id)}{'.wav' if host_resample else suffix}"
            with storage.get_audio(audio.storage_key) as f:
                data = f.read()
            path = audio_dir / name
            if host_resample:
                _ffmpeg_to_wav(data, path)
            else:
                path.write_bytes(data)
            out.append({"utt_id": audio.external_id, "reference": reference, "duration_s": audio.duration,
                        "audio_checksum": audio.checksum, "source": audio.storage_key, "path": path,
                        "audio_name": name,
                        "audio_preprocessing": "host-16khz-mono" if host_resample else "device-native"})
    return out


def prepare_files(paths: Iterable[str], reference: str | None, workdir: Path,
                  *, host_resample: bool = False) -> list[dict]:
    """Stage local files; preserve originals for on-device decoding by default."""
    audio_dir = workdir / "audio"
    audio_dir.mkdir(parents=True)
    out = []
    for index, raw in enumerate(paths):
        src = Path(raw)
        if not src.is_file():
            raise SystemExit(f"audio file not found: {src}")
        suffix = src.suffix.lower()
        if suffix not in SUPPORTED_AUDIO_SUFFIXES:
            raise SystemExit(f"unsupported Android audio extension {suffix!r}: {src}")
        name = f"{index:05d}_{slug(src.stem)}{'.wav' if host_resample else suffix}"
        dest = audio_dir / name
        if host_resample:
            p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "16000",
                                "-c:a", "pcm_s16le", "-f", "wav", str(dest)], capture_output=True)
            if p.returncode:
                raise SystemExit(f"ffmpeg could not convert {src}: {p.stderr.decode(errors='replace').strip()}")
        else:
            shutil.copyfile(src, dest)
        ref = reference if reference is not None else None
        sidecar = src.with_suffix(".txt")
        if ref is None and sidecar.is_file():
            ref = sidecar.read_text(encoding="utf-8").strip()
        out.append({"utt_id": slug(src.stem), "reference": ref, "duration_s": _audio_duration(src),
                "audio_checksum": sha256_file(src), "source": str(src), "path": dest, "audio_name": name,
                "audio_preprocessing": "host-16khz-mono" if host_resample else "device-native"})
    return out


def ensure_remote(adb: Adb, local: Path, remote: str) -> None:
    want = sha256_file(local)
    have = adb.shell(f"sha256sum {_shell_quote(remote)} 2>/dev/null | cut -d' ' -f1", check=False).strip()
    if have != want:
        adb.shell(f"mkdir -p {_shell_quote(str(Path(remote).parent))}")
        adb.push(local, remote)
        have = adb.shell(f"sha256sum {_shell_quote(remote)} 2>/dev/null | cut -d' ' -f1", check=False).strip()
        if have != want:
            raise SystemExit(f"hash mismatch after pushing {local} to {remote}: {have or 'missing'} != {want}")


def build_method_config(model: Path, args) -> tuple[str, dict, str]:
    """Resolve the same method config the server pipeline uses; execution stays outside the hash."""
    from app.config import get_settings
    from app.pipeline.registry import ModelRegistry
    from app.pipeline.run_config import resolve_run_config
    from app.pipeline.whisper_cpp import model_version_for

    model_version = model_version_for(model)
    chunking: dict = {"strategy": "none"}
    model_options: dict = {
        "model_sha256": sha256_file(model),
        "best_of": args.best_of,
        "temperature_fallback": args.fallback,
        "prompt": args.prompt or None,
    }
    if args.vad_model:
        chunking = {
            "strategy": "vad",
            "max_chunk_s": 30.0,
            "vad": {
                "backend": "silero-whispercpp",
                "threshold": args.vad_threshold,
                "min_speech_ms": args.vad_min_speech_ms,
                "min_silence_ms": args.vad_min_silence_ms,
                "speech_pad_ms": args.vad_speech_pad_ms,
            },
        }
        model_options["vad_model_sha256"] = sha256_file(args.vad_model)
        model_options["vad_overlap_s"] = args.vad_overlap_s
    raw = {
        "audio": {"sample_rate": 16000, "preprocessing": "host" if args.host_resample else "device"},
        "chunking": chunking,
        "decoding": {"language": args.language, "beam_size": args.beam_size,
                     "temperature": args.temperature},
        "model_options": model_options,
    }
    options_model = ModelRegistry(get_settings()).options_model(model_version)
    cfg, cfg_hash = resolve_run_config(model_version, raw, options_model)
    return model_version, cfg, cfg_hash


def execution_meta(args, machine: str, device: dict, binary: Path, *, target: str = "android",
                   transport: str = "adb") -> dict:
    """Everything that describes where/how the method ran, never what the method was."""
    return {
        "target": target,
        "transport": transport,
        "machine": machine,
        "mode": args.mode,
        "threads": args.threads,
        "adb_serial": getattr(args, "serial", None) if target == "android" else None,
        "binary": {"path": str(binary), "sha256": sha256_file(binary), "version": args.whisper_version},
        "device": {k: device.get(k) for k in ("manufacturer", "model", "device", "android_release", "sdk", "abi",
                                              "soc_manufacturer", "soc_model", "build_fingerprint")}
        if target == "android" else device,
    }


def runtime_meta(args, machine: str, device: dict, binary: Path, *, target: str = "android") -> dict:
    if target == "android":
        hardware = {k: device.get(k) for k in ("manufacturer", "model", "device", "soc_model", "abi")}
    else:
        hardware = {"abi": device.get("abi")}
    return {
        "name": "whisper.cpp",
        "target": target,
        "machine": machine,
        "mode": args.mode,
        "threads": args.threads,
        "version": args.whisper_version,
        "binary_sha256": sha256_file(binary),
        "abi": device.get("abi"),
        "device": hardware,
    }


def speed_meta(batch_metrics: dict | None, args) -> dict:
    if batch_metrics:
        return {
            "scope": "warm-batch-aggregate",
            "mode": args.mode,
            "threads": args.threads,
            "files": batch_metrics.get("files"),
            "pipeline_s": batch_metrics.get("warm_pipeline_s"),
            "audio_s": batch_metrics.get("audio_duration_s"),
            "rtf": batch_metrics.get("warm_pipeline_rtf"),
        }
    return {"scope": "per-file-cold", "mode": args.mode, "threads": args.threads}


def _print_summary(meta: dict, out: Path) -> None:
    s = meta["summary"]
    execution = meta.get("execution") or {}
    target = execution.get("target")
    d = execution.get("device") or execution.get("device_details") or {}
    binary = (execution.get("binary") or {})
    cfg = meta.get("config") or {}
    model_sha = (cfg.get("model_options") or {}).get("model_sha256") or ""
    if target == "android":
        print(f"{s.get('runs_total', 0)} files on {d.get('manufacturer')} {d.get('model')} "
              f"(Android {d.get('android_release')}, {d.get('abi')})")
    else:
        print(f"{s.get('runs_total', 0)} files on {execution.get('machine')} ({d.get('abi') or 'host'})")
    print(f"model {meta.get('model')} · threads {execution.get('threads')} · "
          f"beam {((cfg.get('decoding') or {}).get('beam_size'))} · "
          f"binary {str(binary.get('sha256', ''))[:12]} · "
          f"model {str(model_sha)[:12]}")
    if s.get("wer"):
        print(f"WER {s['wer']['micro']:.2%} (micro), CER {s['cer']['micro']:.2%}, "
              f"{s['runs_done']} done / {s['runs_failed']} failed")
    batch = meta.get("batch_metrics")
    if batch and batch.get("mode") == "warm-batch":
        load_s = batch.get("load_s")
        total_s = batch.get("whisper_cli_total_s")
        warm_s = batch.get("warm_pipeline_s")
        print(f"warm batch: {batch.get('files')} files; model load {load_s if load_s is not None else 'n/a'} s; "
              f"CLI total {total_s if total_s is not None else 'n/a'} s; "
              f"warm pipeline {warm_s if warm_s is not None else 'n/a'} s")
        rtf = batch.get("warm_pipeline_rtf")
        if rtf is not None:
            wall = batch.get("host_adb_wall_s", batch.get("host_wall_s"))
            label = "ADB command wall" if target == "android" else "host wall"
            print(f"warm pipeline RTF {rtf:.3f}" + (f"; {label} {wall:.2f} s" if wall is not None else ""))
        if batch.get("peak_rss_mb"):
            print(f"peak RSS {batch['peak_rss_mb']:.0f} MB (whole process)")
    elif (s.get("latency_s") or {}).get("mean") is not None:
        print(f"latency p50 {s['latency_s']['p50']:.2f} s, p95 {s['latency_s']['p95']:.2f} s; "
              f"RTF {s['rtf']['mean']:.3f} (cold process-per-file, includes load)")
        if (s.get("inference_rtf") or {}).get("mean") is not None:
            print(f"inference RTF {(s['inference_rtf'] or {})['mean']:.3f}")
        if s.get("peak_rss_mb_max"):
            print(f"peak RSS {s['peak_rss_mb_max']:.0f} MB")
    print(f"export: {out}")



def main() -> None:
    from app.config import get_settings

    st = get_settings()
    ap = argparse.ArgumentParser(
        description="Run the shared whisper.cpp method on Android (adb) or the local host")
    ap.add_argument("--target", choices=("android", "host"), default=st.execution_target,
                    help="execution target: adb/phone or local host (default EXECUTION_TARGET)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="dataset name in this testbed DB, e.g. librispeech-test-clean")
    src.add_argument("--audio", action="append", help="one local audio file (repeatable); reference from --reference "
                                                      "or a .txt sidecar with the same stem")
    ap.add_argument("--reference", help="reference transcript for a single --audio file")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--utt", action="append", help="restrict a dataset to these utterance IDs (repeatable)")
    ap.add_argument("--utt-file", type=Path, help="file with one utterance ID per line (repeatable with --utt)")
    ap.add_argument("--adb", default=default_adb(st),
                    help="adb binary (android target); default ANDROID_ADB, PATH, or the Android SDK")
    ap.add_argument("--serial", help="device serial (android target)")
    ap.add_argument("--binary", help="whisper-cli binary; default WHISPER_CPP_ANDROID_BINARY for android, "
                                     "WHISPER_CPP_HOST_BINARY for host")
    ap.add_argument("--model", default=st.whisper_cpp_model, help="ggml model file; default WHISPER_CPP_MODEL")
    ap.add_argument("--whisper-version", default=st.whisper_cpp_version,
                    help="recorded in metadata; probed from the binary when possible")
    ap.add_argument("--threads", type=int, default=st.execution_threads,
                    help="execution metadata; default EXECUTION_THREADS")
    ap.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE)
    ap.add_argument("--best-of", type=int, default=DEFAULT_BEAM_SIZE)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--fallback", action="store_true", help="allow whisper.cpp temperature fallback (off by default)")
    ap.add_argument("--mode", choices=("warm-batch", "cold-per-file"), default="warm-batch",
                    help="warm-batch loads the model once; cold-per-file starts a fresh CLI process per file "
                         "(android only)")
    ap.add_argument("--host-resample", action="store_true",
                    help="convert to 16 kHz mono on the host instead of on the phone")
    ap.add_argument("--vad-model", type=Path, help="ggml Silero VAD model")
    ap.add_argument("--vad-threshold", type=float, default=0.5)
    ap.add_argument("--vad-min-speech-ms", type=int, default=250)
    ap.add_argument("--vad-min-silence-ms", type=int, default=100)
    ap.add_argument("--vad-speech-pad-ms", type=int, default=30)
    ap.add_argument("--vad-overlap-s", type=float, default=0.1)
    ap.add_argument("--language", default="en")
    ap.add_argument("--prompt", help="whisper.cpp initial prompt, e.g. a comma-separated company vocabulary")
    ap.add_argument("--normalization", help="default: NORMALIZER from .env")
    ap.add_argument("--machine", help="stable execution label (part of the run identity); default "
                                      "android-<model> or host-<node>")
    ap.add_argument("--out", help="default results/exports/<machine>_<model>_<hash8>_<norm>.jsonl.gz")
    ap.add_argument("--force", action="store_true", help="overwrite an existing export")
    ap.add_argument("--raw-json", help="also write the per-file timings and device state here")
    sink = ap.add_mutually_exclusive_group()
    sink.add_argument("--persist", dest="persist", action="store_true", default=None,
                      help="write the runs to this machine's database (default with --dataset)")
    sink.add_argument("--no-persist", dest="persist", action="store_false",
                      help="write only the portable export, not database rows")
    ap.add_argument("--dry-run", action="store_true",
                    help="prepare and print the file plan without touching a device or running whisper-cli")
    args = ap.parse_args()

    if args.target == "host" and args.serial:
        raise SystemExit("--serial is only valid with --target android")
    if args.target == "host" and args.mode != "warm-batch":
        raise SystemExit("--mode cold-per-file is only available with --target android")
    if args.binary is None:
        args.binary = st.whisper_cpp_android_binary if args.target == "android" else st.whisper_cpp_host_binary
    if args.utt_file:
        if not args.dataset:
            raise SystemExit("--utt-file requires --dataset")
        extra = [line.strip() for line in args.utt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        args.utt = [*(args.utt or []), *extra]

    binary, model = Path(args.binary), Path(args.model)
    if not binary.is_file():
        hint = ("run scripts/build_android_whisper.sh" if args.target == "android"
                else "build whisper.cpp locally or pass --binary")
        raise SystemExit(f"whisper.cpp binary not found: {binary} ({hint})")
    if not model.is_file():
        raise SystemExit(f"model not found: {model} (download a ggml model, see docs/ANDROID.md)")
    if args.vad_model and not args.vad_model.is_file():
        raise SystemExit(f"VAD model not found: {args.vad_model}")
    if args.reference and len(args.audio or []) != 1:
        raise SystemExit("--reference is only valid with exactly one --audio")
    if args.threads < 1 or args.beam_size < 1 or args.best_of < 1:
        raise SystemExit("threads, beam size and best-of must be positive")
    binary, model = binary.resolve(), model.resolve()  # the host batch runs with cwd=<temporary workdir>

    from app.evaluation.summary import git_commit, summarize

    model_version, method_cfg, method_hash = build_method_config(model, args)
    normalization = args.normalization or st.normalizer
    remote_root = st.android_remote_root
    adb = Adb(args.adb, args.serial) if args.target == "android" else None
    device: dict = {}
    if args.target == "android" and not args.dry_run:
        select_device(adb)
        device = device_info(adb)
    elif args.target == "host":
        device = {"abi": platform.machine(), "platform": platform.platform()}

    state_before = state_after = None
    prefix = "asr-android-" if args.target == "android" else "asr-host-whisper-cpp-"
    with tempfile.TemporaryDirectory(prefix=prefix) as td:
        workdir = Path(td)
        if args.dataset:
            rows = prepare_dataset(args.dataset, args.limit, args.utt, workdir,
                                   host_resample=args.host_resample)
        else:
            rows = prepare_files(args.audio or [], args.reference, workdir,
                                 host_resample=args.host_resample)
        if args.dry_run:
            for r in rows:
                print(f"{r['utt_id']}\t{r['duration_s']:.2f}s\t{r['path']}")
            print(f"{len(rows)} file(s) ready; no device or whisper-cli was touched (--dry-run)")
            return

        if args.target == "android":
            assert adb is not None and device
            print(f"device: {device.get('manufacturer')} {device.get('model')} · Android "
                  f"{device.get('android_release')} ({device.get('abi')}) · "
                  f"{device.get('soc_model') or device.get('hardware') or 'SoC unknown'}", file=sys.stderr)
            state_before = device_state(adb)
            adb.shell(f"mkdir -p {_shell_quote(remote_root)}/audio")
            ensure_remote(adb, binary, f"{remote_root}/whisper-cli")
            ensure_remote(adb, model, f"{remote_root}/model.bin")
            if args.vad_model:
                ensure_remote(adb, args.vad_model, f"{remote_root}/vad.bin")
            adb.shell(f"chmod 755 {_shell_quote(remote_root)}/whisper-cli")
            try:
                version_text = adb.shell(f"{_shell_quote(remote_root)}/whisper-cli --version")
            except AdbError as e:
                raise SystemExit(f"the phone could not execute whisper-cli from {remote_root}: {e}\n"
                                 f"Check `adb shell ls -l {remote_root}/whisper-cli`; some OEM builds "
                                 "block execution there. See docs/ANDROID.md troubleshooting.") from e
            m = re.search(r"version:\s*(\S+)", version_text)
            if m:
                args.whisper_version = m.group(1)
            else:
                print(f"warning: could not parse whisper-cli --version output: {version_text.strip()!r}",
                      file=sys.stderr)
            for r in rows:
                adb.push(r["path"], f"{remote_root}/audio/{r['audio_name']}")

            batch_metrics = None
            if args.mode == "warm-batch":
                from scripts.android_batch import run_warm_batch
                results, batch_metrics = run_warm_batch(
                    adb, remote_root, rows, args, workdir, slug=slug,
                    parse_timings=parse_timings, parse_whisper_json=parse_whisper_json)
                print(f"warm batch: {batch_metrics['files']} files; model load "
                      f"{batch_metrics.get('load_s') if batch_metrics.get('load_s') is not None else 'n/a'} s; "
                      f"CLI total {batch_metrics.get('whisper_cli_total_s') if batch_metrics.get('whisper_cli_total_s') is not None else 'n/a'} s; "
                      f"ADB command wall {batch_metrics['host_adb_wall_s']} s", file=sys.stderr)
            else:
                results = []
                for i, r in enumerate(rows, 1):
                    print(f"[{i}/{len(rows)}] {r['utt_id']} ...", file=sys.stderr, end=" ", flush=True)
                    try:
                        run = run_one(adb, remote_root, r["audio_name"], threads=args.threads,
                                      beam_size=args.beam_size, best_of=args.best_of, language=args.language,
                                      temperature=args.temperature, fallback=args.fallback, prompt=args.prompt,
                                      vad_model=bool(args.vad_model), vad_threshold=args.vad_threshold,
                                      vad_min_speech_ms=args.vad_min_speech_ms,
                                      vad_min_silence_ms=args.vad_min_silence_ms,
                                      vad_speech_pad_ms=args.vad_speech_pad_ms,
                                      vad_overlap_s=args.vad_overlap_s)
                        run.update({k: r[k] for k in ("utt_id", "reference", "duration_s", "audio_checksum", "source")})
                        run["status"] = "done"
                        run["mode"] = "cold-per-file"
                        print(f"{run.get('total_s', 0):.2f}s", file=sys.stderr)
                    except DeviceRunError as e:
                        run = {"utt_id": r["utt_id"], "reference": r["reference"], "duration_s": r["duration_s"],
                               "audio_checksum": r["audio_checksum"], "source": r["source"], "status": "failed",
                               "error": str(e), "mode": "cold-per-file",
                               "started_at": datetime.now(timezone.utc).isoformat()}
                        print("FAILED", file=sys.stderr)
                    results.append(run)
            state_after = device_state(adb)
        else:
            shutil.copyfile(model, workdir / "model.bin")
            if args.vad_model:
                shutil.copyfile(args.vad_model, workdir / "vad.bin")
            try:
                version = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=30)
                m = re.search(r"version:\s*(\S+)", f"{version.stdout}\n{version.stderr}")
                if m:
                    args.whisper_version = m.group(1)
            except (OSError, subprocess.SubprocessError):
                pass
            results, batch_metrics = run_local_batch(binary, workdir, rows, args)

    if args.target == "android":
        machine = args.machine or f"android-{slug(str(device.get('model') or 'device'))}"
        transport = "adb"
    else:
        machine = args.machine or f"host-{slug(platform.node() or 'unknown')}"
        transport = "local"
    execution = execution_meta(args, machine, device, binary, target=args.target, transport=transport)
    if args.target == "android":
        execution["device_details"] = device  # full evidence; execution_key hashes only stable fields
    execution = attach_execution_key(execution)
    runtime = runtime_meta(args, machine, device, binary, target=args.target)
    runtime["execution_key"] = execution["key"]
    rows = export_rows(results, normalization, method_hash, runtime=runtime, execution=execution)
    summary = summarize(summary_rows(rows))
    out = Path(args.out or (f"results/exports/{slug(machine)}_{slug(model_version)}_"
                            f"{method_hash[:8]}_{normalization}.jsonl.gz"))
    done = [r for r in results if r["status"] == "done"]
    runtime_details = {
        "whisper_version": args.whisper_version,
        "systeminfo": done[0].get("systeminfo") if done else None,
        "model_metadata": done[0].get("whisper_model") if done else None,
    }
    meta = {
        "format": 1, "model": model_version, "model_version": model_version,
        "dataset": args.dataset or "files", "machine": machine,
        "config_hash": method_hash, "config": method_cfg, "normalization": normalization,
        "execution": execution, "execution_key": execution["key"],
        "speed": speed_meta(batch_metrics, args),
        "selection": {"limit": args.limit, "utts": args.utt},
        "exported_at": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
        "files": len(rows), "summary": summary,
        "batch_metrics": batch_metrics,
        "runtime_details": runtime_details,
    }
    if args.target == "android":
        meta["device_state_before"] = state_before
        meta["device_state_after"] = state_after
    try:
        meta_path = write_export(rows, meta, out, args.force)
    except FileExistsError as e:
        raise SystemExit(str(e)) from e
    if args.raw_json:
        raw = Path(args.raw_json)
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps({"meta": {k: v for k, v in meta.items() if k != "summary"},
                                   "results": results}, indent=2, default=str))
        print(f"raw: {raw}", file=sys.stderr)
    print(f"meta: {meta_path}", file=sys.stderr)
    persist = args.persist if args.persist is not None else bool(args.dataset)
    if persist:
        if not args.dataset:
            raise SystemExit("--persist requires --dataset; local --audio files have no database Audio row")
        from app.db.session import make_engine, make_session_factory
        from app.pipeline.result_store import persist_results
        sf = make_session_factory(make_engine(st.database_url))
        counts = persist_results(sf, dataset=args.dataset, model_version=model_version, config=method_cfg,
                                 config_hash=method_hash, rows=rows, execution=execution, batch=batch_metrics,
                                 normalization=normalization)
        print(f"database: {counts['inserted']} inserted, {counts['updated']} updated, "
              f"{counts['skipped']} already present, {counts['missing_audio']} missing audio", file=sys.stderr)
        if counts["missing_audio"]:
            raise SystemExit(f"{counts['missing_audio']} rows had no Audio row in {args.dataset!r}; "
                             "import the dataset first (scripts/import_librispeech.py)")
    _print_summary(meta, out)


if __name__ == "__main__":
    main()
