"""Warm-batch helpers shared by the whisper.cpp runner's Android and host targets."""
from __future__ import annotations

import io
import json
import shlex
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def build_arguments(rows: list[dict], args, slug: Callable[[str], str]) -> tuple[str, list[str]]:
    """Build a whisper-cli response file; its model context is reused across input files."""
    if args.prompt and ("\n" in args.prompt or "\r" in args.prompt):
        raise ValueError("prompt must not contain newlines")
    cli_args = ["-m", "model.bin", "-t", str(args.threads), "-bs", str(args.beam_size),
                "-bo", str(args.best_of), "-tp", f"{args.temperature:g}", "-l", args.language, "-oj"]
    if not args.fallback:
        cli_args.append("-nf")
    if args.prompt:
        cli_args.extend(["--prompt", args.prompt])
    if args.vad_model:
        cli_args.extend(["--vad", "-vm", "vad.bin", "-vt", f"{args.vad_threshold:g}",
                         "-vspd", str(args.vad_min_speech_ms), "-vsd", str(args.vad_min_silence_ms),
                         "-vp", str(args.vad_speech_pad_ms), "-vo", f"{args.vad_overlap_s:g}"])

    output_names = []
    for index, row in enumerate(rows):
        audio_name = row["audio_name"]
        if any(char in audio_name for char in "\r\n"):
            raise ValueError("audio filename must not contain newlines")
        output_name = f"{index:05d}_{slug(row['utt_id'])}"
        output_names.append(output_name)
        cli_args.extend(["-f", f"audio/{audio_name}", "-of", f"out/{output_name}"])
    return "\n".join(cli_args) + "\n", output_names


def batch_script(remote_root: str) -> str:
    """Run whisper-cli once over all inputs and sample process-wide peak RSS."""
    root = shlex.quote(remote_root)
    return f"""cd {root} || exit 1
rm -rf out && mkdir -p out
./whisper-cli @args.txt >out/stdout 2>out/stderr &
pid=$!
peak=0
while kill -0 "$pid" 2>/dev/null; do
  v=$(awk '/VmHWM/ {{print $2}}' /proc/$pid/status 2>/dev/null)
  if [ -n "$v" ] && [ "$v" -gt "$peak" ]; then peak=$v; fi
  sleep 0.05
done
wait "$pid"; rc=$?
echo "$peak" >out/peak
echo "$rc" >out/exit
exit 0
"""


def read_batch_output(payload: bytes) -> dict[str, bytes]:
    """Read regular files directly under out/ from Android's toybox tar stream."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        for member in archive.getmembers():
            parts = Path(member.name).parts
            if not member.isfile() or len(parts) != 2 or parts[0] != "out":
                continue
            stream = archive.extractfile(member)
            if stream is not None:
                files[parts[1]] = stream.read()
    return files


def run_warm_batch(adb, remote_root: str, rows: list[dict], args, workdir: Path, *, slug,
                   parse_timings, parse_whisper_json) -> tuple[list[dict], dict]:
    """Run a warm model batch; file transfer and host-side scoring are outside this timing."""
    args_text, output_names = build_arguments(rows, args, slug)
    args_path = workdir / "whisper-args.txt"
    args_path.write_text(args_text, encoding="utf-8")
    adb.push(args_path, f"{remote_root}/args.txt")

    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.monotonic()
    proc = adb.run("shell", batch_script(remote_root), check=False)
    host_adb_wall_s = round(time.monotonic() - wall_start, 3)
    if proc.returncode:
        raise RuntimeError(f"adb batch execution failed ({proc.returncode}): "
                           f"{(proc.stderr or proc.stdout).strip()[-2000:]}")

    tar = adb.exec_out(f"toybox tar -C {shlex.quote(remote_root)} -cf - out", check=False)
    files = read_batch_output(tar)
    stderr = files.get("stderr", b"").decode(errors="replace").replace("\r\n", "\n")
    timings = parse_timings(stderr)
    try:
        cli_exit_code = int(files.get("exit", b"").decode(errors="replace").strip())
    except ValueError:
        cli_exit_code = None
    peak_text = files.get("peak", b"").decode(errors="replace").strip()
    peak_kb = int(peak_text) if peak_text.isdigit() and int(peak_text) > 0 else None

    results = []
    common = ("utt_id", "reference", "duration_s", "audio_checksum", "source")
    for row, output_name in zip(rows, output_names):
        raw_json = files.get(f"{output_name}.json")
        if raw_json is None:
            results.append({**{key: row[key] for key in common}, "status": "failed",
                            "error": f"whisper-cli produced no output (exit {cli_exit_code})",
                            "started_at": started_at})
            continue
        try:
            parsed = parse_whisper_json(raw_json.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            results.append({**{key: row[key] for key in common}, "status": "failed",
                            "error": f"invalid whisper-cli JSON: {exc}", "started_at": started_at})
            continue
        results.append({**parsed, "whisper_model": parsed.get("model"),
                **{key: row[key] for key in common}, "status": "done",
                "mode": "warm-batch",
                        "started_at": started_at})

    total_s, load_s = timings.get("total_s"), timings.get("load_s")
    warm_pipeline_s = max(0.0, total_s - (load_s or 0.0)) if total_s is not None else None
    audio_duration_s = sum(row["duration_s"] for row in rows)
    batch = {
        "mode": "warm-batch", "files": len(rows), "cli_exit_code": cli_exit_code,
        "timings": timings, "load_s": load_s, "whisper_cli_total_s": total_s,
        "warm_pipeline_s": warm_pipeline_s, "audio_duration_s": audio_duration_s,
        "warm_pipeline_rtf": warm_pipeline_s / audio_duration_s
        if warm_pipeline_s is not None and audio_duration_s else None,
        "host_adb_wall_s": host_adb_wall_s,
        "peak_rss_mb": round(peak_kb / 1024, 1) if peak_kb else None,
        "started_at": started_at,
    }
    return results, batch
