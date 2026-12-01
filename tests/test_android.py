import gzip
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.evaluation.summary import summarize
from app.pipeline.run_config import config_hash
from scripts.whisper_cpp_bench import (_print_summary, bench_script, build_method_config, export_rows,
                                       parse_battery, parse_freqs, parse_stdout_transcript, parse_thermal,
                                       parse_timings, parse_whisper_json, run_one, slug, summary_rows, write_export)
from scripts.android_batch import build_arguments, read_batch_output, run_warm_batch

REMOTE_ROOT = "/data/local/tmp/asr-bench"  # default staging dir; helpers take it as an argument


def test_execution_defaults_come_from_the_environment(monkeypatch):
    from app.config import Settings

    monkeypatch.setenv("EXECUTION_TARGET", "host")
    monkeypatch.setenv("EXECUTION_THREADS", "2")
    monkeypatch.setenv("WHISPER_CPP_MODEL", "data/models/ggml-base.bin")
    s = Settings()
    assert s.execution_target == "host" and s.execution_threads == 2
    assert s.whisper_cpp_model == "data/models/ggml-base.bin"


def test_parse_timings_reads_the_cli_lines():
    text = """\
whisper_print_timings:     load time =    33.61 ms
whisper_print_timings:     fallbacks =   1 p /   2 h
whisper_print_timings:      mel time =     5.00 ms
whisper_print_timings:   encode time =   120.50 ms /     1 runs (  120.50 ms per run)
whisper_print_timings:   decode time =   240.25 ms /     8 runs (   30.03 ms per run)
whisper_print_timings:    total time =   400.00 ms
"""
    t = parse_timings(text)
    assert t["load_s"] == 0.03361
    assert t["encode_s"] == 0.1205
    assert t["decode_s"] == 0.24025
    assert t["total_s"] == 0.4
    assert t["fallback_prompt"] == 1 and t["fallback_hits"] == 2


def test_parse_whisper_json_joins_segments():
    data = {"systeminfo": "WHISPER : NEON = 1", "model": {"type": "tiny", "multilingual": True},
            "result": {"language": "en"},
            "transcription": [{"text": " Apply Kwikseal"}, {"text": " around the flange."}]}
    out = parse_whisper_json(json.dumps(data))
    assert out["transcript"] == "Apply Kwikseal around the flange."
    assert out["segments"] == 2
    assert out["language"] == "en"
    assert out["model"]["multilingual"] is True


def test_parse_stdout_is_a_fallback():
    text = "[00:00:00.000 --> 00:00:01.000]   hello\n[00:00:01.000 --> 00:00:02.000]   world\n"
    assert parse_stdout_transcript(text) == "hello world"


def test_parse_device_state():
    assert parse_battery("  level: 87\n  temperature: 301\n  status: 2\n") == {
        "level_pct": 87, "temperature_c": 30.1, "status": 2}
    assert parse_thermal("Thermal Status: 3\n")["status"] == 3
    assert parse_freqs("cpu0: 1800000\ncpu1: 2400000\n") == {"cpu0": 1800000, "cpu1": 2400000}
    assert slug("Pixel 8 Pro") == "pixel-8-pro"


def test_bench_script_records_output_and_disables_fallback():
    script = bench_script("/data/local/tmp/asr-bench", "a.wav", 4, 5, 5, "en", 0.0, False,
                          "Kwikseal, Hydralyne")
    assert "-oj -of out" in script
    assert "-nf" in script
    assert "--prompt 'Kwikseal, Hydralyne'" in script
    assert " -p " not in script  # -p means processors in whisper.cpp, not prompt
    assert "VmHWM" in script and "out.peak" in script
    assert "cd /data/local/tmp/asr-bench" in script


def test_batch_arguments_runs_multiple_inputs_with_device_vad():
    args = SimpleNamespace(threads=4, beam_size=5, best_of=5, temperature=0.0, language="en",
                           fallback=False, prompt=None, vad_model="vad.bin", vad_threshold=0.5,
                           vad_min_speech_ms=250, vad_min_silence_ms=100, vad_speech_pad_ms=30,
                           vad_overlap_s=0.1)
    text, names = build_arguments([{"utt_id": "utt-1", "audio_name": "utt-1.wav"},
                                   {"utt_id": "utt-2", "audio_name": "utt-2.wav"}], args, slug)
    assert names == ["00000_utt-1", "00001_utt-2"]
    assert text.count("-f\naudio/") == 2
    assert "-of\nout/00000_utt-1" in text and "-of\nout/00001_utt-2" in text
    assert "--vad" in text and "-vm\nvad.bin" in text
    assert "-nf" in text


def test_read_batch_output_only_returns_direct_output_files():
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name, content in (("out/a.json", b"{}"), ("out/nested/ignored", b"x")):
            data = io.BytesIO(content)
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, data)
    assert read_batch_output(payload.getvalue()) == {"a.json": b"{}"}


def test_warm_batch_records_batch_timing_not_per_file_latency(tmp_path):
    class FakeAdb:
        def __init__(self):
            self.pushed = []

        def push(self, local, remote):
            self.pushed.append((str(local), remote))

        def run(self, *args, **kwargs):
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def exec_out(self, command, check=True):
            payload = io.BytesIO()
            files = {
                "out/00000_u1.json": json.dumps({"model": {"type": "tiny"},
                                                  "transcription": [{"text": " hello"}],
                                                  "result": {"language": "en"}}).encode(),
                "out/stderr": b"whisper_print_timings: load time = 100.00 ms\n"
                              b"whisper_print_timings: total time = 1000.00 ms\n",
                "out/exit": b"0\n",
                "out/peak": b"1024\n",
            }
            with tarfile.open(fileobj=payload, mode="w") as archive:
                for name, content in files.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    archive.addfile(member, io.BytesIO(content))
            return payload.getvalue()

    args = SimpleNamespace(threads=4, beam_size=5, best_of=5, temperature=0.0, language="en",
                           fallback=False, prompt=None, vad_model=None, vad_threshold=0.5,
                           vad_min_speech_ms=250, vad_min_silence_ms=100, vad_speech_pad_ms=30,
                           vad_overlap_s=0.1)
    adb = FakeAdb()
    rows, batch = run_warm_batch(adb, REMOTE_ROOT, [{"utt_id": "u1", "audio_name": "u1.wav",
                                                     "reference": "hello", "duration_s": 2.0,
                                                     "audio_checksum": "abc", "source": "audio/u1.wav"}],
                                 args, tmp_path, slug=slug, parse_timings=parse_timings,
                                 parse_whisper_json=parse_whisper_json)
    assert rows[0]["transcript"] == "hello" and rows[0]["status"] == "done"
    assert rows[0]["whisper_model"] == {"type": "tiny"}
    assert "total_s" not in rows[0]
    assert batch["load_s"] == 0.1 and batch["warm_pipeline_s"] == 0.9
    assert batch["warm_pipeline_rtf"] == 0.45 and batch["peak_rss_mb"] == 1.0
    assert adb.pushed[0][1] == f"{REMOTE_ROOT}/args.txt"


def test_run_one_reads_output_files_by_absolute_path():
    class FakeAdb:
        def __init__(self):
            self.calls = []

        def run(self, *args, **kwargs):
            return SimpleNamespace(returncode=0)

        def exec_out(self, command, check=True):
            self.calls.append(command)
            if command.endswith(".stderr"):
                return b"whisper_print_timings:     load time = 10.00 ms\n" \
                       b"whisper_print_timings:    total time = 110.00 ms\n"
            if command.endswith(".json"):
                return json.dumps({"transcription": [{"text": " hello"}], "result": {"language": "en"}}).encode()
            if command.endswith(".peak"):
                return b"12345"
            return b""

    adb = FakeAdb()
    result = run_one(adb, REMOTE_ROOT, "a.wav", threads=4, beam_size=5, best_of=5, language="en",
                     temperature=0.0, fallback=False, prompt=None)
    assert result["transcript"] == "hello"
    assert result["total_s"] == 0.11
    assert result["inference_s"] == 0.1
    assert result["peak_rss_mb"] == 12.1
    assert all(cmd.startswith(f"cat {REMOTE_ROOT}/out") for cmd in adb.calls)
    assert adb.calls


def test_config_hash_is_stable_and_meaningful():
    cfg = {"runtime": {"name": "whisper.cpp", "binary_sha256": "abc"}, "threads": 4}
    assert config_hash("whisper-cpp-tiny", cfg) == config_hash("whisper-cpp-tiny", dict(reversed(list(cfg.items()))))
    assert config_hash("whisper-cpp-tiny", cfg) != config_hash("whisper-cpp-tiny", {**cfg, "threads": 2})
    assert config_hash("whisper-cpp-tiny", cfg) != config_hash("whisper-cpp-base", cfg)


def _android_args(model, **overrides):
    values = dict(threads=4, beam_size=5, best_of=5, temperature=0.0, language="en", fallback=False,
                  prompt=None, vad_model=None, vad_threshold=0.5, vad_min_speech_ms=250,
                  vad_min_silence_ms=100, vad_speech_pad_ms=30, vad_overlap_s=0.1,
                  host_resample=False, mode="warm-batch", serial="phone", whisper_version="v1.9.6")
    values.update(overrides)
    return SimpleNamespace(**values)


def test_android_method_config_uses_shared_hash_and_excludes_execution(tmp_path):
    model = tmp_path / "ggml-tiny.bin"
    model.write_bytes(b"model")
    args = _android_args(model)
    model_version, cfg, method_hash = build_method_config(model, args)
    assert model_version == "whisper-cpp-tiny"
    assert cfg["audio"]["preprocessing"] == "device"
    assert cfg["chunking"]["strategy"] == "none"
    assert len(cfg["model_options"]["model_sha256"]) == 64
    assert "threads" not in cfg and "execution" not in cfg
    # Only execution changes: the method hash is unchanged.
    assert build_method_config(model, _android_args(model, mode="cold-per-file", threads=1))[2] == method_hash


def test_android_method_config_hash_changes_with_the_audio_path(tmp_path):
    model = tmp_path / "ggml-tiny.bin"
    model.write_bytes(b"model")
    _, _, device_hash = build_method_config(model, _android_args(model))
    _, _, host_hash = build_method_config(model, _android_args(model, host_resample=True))
    assert device_hash != host_hash


def test_export_rows_score_and_summarize():
    results = [{
        "utt_id": "u1", "reference": "hello world", "transcript": "hello word", "status": "done",
        "audio_checksum": "abc", "duration_s": 2.0, "total_s": 1.0, "inference_s": 0.8,
        "peak_rss_mb": 300.0, "host_wall_s": 2.2, "started_at": "2026-12-01T00:00:00+00:00",
        "segments": 1, "timings": {},
    }]
    rows = export_rows(results, "whisper-en-v1", "hash")
    assert rows[0]["wer"] == 0.5
    assert rows[0]["word_substitutions"] == 1
    assert rows[0]["latency_s"] == 1.0
    assert rows[0]["profile"]["timings"]["inference_s"] == 0.8
    summary = summarize(summary_rows(rows))
    assert summary["wer"]["micro"] == 0.5
    assert summary["inference_rtf"]["mean"] == 0.4


def test_done_row_without_timings_does_not_crash_the_summary():
    result = {"utt_id": "u1", "reference": "hello", "transcript": "hello", "status": "done",
              "audio_checksum": "abc", "duration_s": 1.0, "total_s": None, "inference_s": None,
              "started_at": "2026-12-01T00:00:00+00:00"}
    rows = export_rows([result], "whisper-en-v1", "hash")
    summary = summarize(summary_rows(rows))
    assert summary["wer"]["micro"] == 0.0
    assert summary["latency_s"]["mean"] is None
    assert summary.get("inference_rtf", {}).get("mean") is None


def test_failed_row_does_not_enter_the_summary():
    result = {"utt_id": "u1", "reference": "hello", "status": "failed", "error": "boom",
              "audio_checksum": "abc", "duration_s": 1.0}
    rows = export_rows([result], "whisper-en-v1", "hash")
    summary = summarize(summary_rows(rows))
    assert summary["runs_failed"] == 1 and summary["runs_done"] == 0
    assert rows[0]["transcript"] is None and rows[0]["wer"] is None


def test_merged_runner_rejects_android_only_mode_for_host(monkeypatch):
    from scripts import whisper_cpp_bench

    monkeypatch.setattr(sys, "argv", ["whisper_cpp_bench", "--target", "host", "--mode", "cold-per-file",
                                      "--audio", "x.wav"])
    with pytest.raises(SystemExit, match="cold-per-file"):
        whisper_cpp_bench.main()


def test_host_summary_uses_host_wall_not_adb(capsys):
    meta = {
        "model": "whisper-cpp-tiny",
        "config": {"model_options": {"model_sha256": "a" * 64}, "decoding": {"beam_size": 5}},
        "execution": {"target": "host", "machine": "laptop", "threads": 4, "device": {"abi": "x86_64"},
                      "binary": {"sha256": "b" * 64}},
        "summary": {"runs_total": 1, "runs_done": 1, "runs_failed": 0,
                    "wer": {"micro": 0.1}, "cer": {"micro": 0.05}},
        "batch_metrics": {"mode": "warm-batch", "files": 1, "load_s": 1.0, "whisper_cli_total_s": 2.0,
                          "warm_pipeline_s": 1.0, "warm_pipeline_rtf": 0.5, "host_wall_s": 2.1},
    }
    _print_summary(meta, Path("/tmp/x.jsonl.gz"))
    out = capsys.readouterr().out
    assert "laptop (x86_64)" in out and "host wall 2.10 s" in out and "ADB" not in out


def test_write_export_is_readable_with_gzip_and_meta(tmp_path):
    row = {"utt_id": "u1", "status": "done", "wer": None}
    meta = {"format": 1, "model": "whisper.cpp-tiny"}
    out = tmp_path / "x.jsonl.gz"
    meta_path = write_export([row], meta, out, force=False)
    with gzip.open(out, "rt", encoding="utf-8") as f:
        assert json.loads(f.readline())["utt_id"] == "u1"
    assert json.loads(meta_path.read_text())["model"] == "whisper.cpp-tiny"
