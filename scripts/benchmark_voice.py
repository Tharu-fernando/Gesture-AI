"""Local Voice Recognition Benchmark for GestureVoice.

Records ~20 real voice commands in your own voice (saved ONLY on your PC under
%APPDATA%\\GestureVoice\\benchmark_recordings\\) and measures real accuracy,
rejections, wrong risky actions, and recognition delay for each engine.

Usage:
    # Step 1: Record the 20 commands in your own voice (saved locally only)
    python scripts/benchmark_voice.py --record

    # Step 2: Benchmark Offline Vosk on your saved recordings
    python scripts/benchmark_voice.py --run

    # Optional: Also benchmark OpenAI Whisper online backup (requires saved CredMan key)
    python scripts/benchmark_voice.py --run --include-online
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gesturevoice.services.speech_engines import (
    OpenAIWhisperOnlineBackup,
    VoskOfflineRecognizer,
    is_risky_command,
)
from gesturevoice.services.voice_worker import (
    _prepare_16k_pcm,
    _resample,
    _select_best_input_device,
)

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class BenchmarkPrompt:
    id: str
    expected: str          # "" means non-command / silence that MUST be rejected
    category: str          # "stop" | "fixed" | "risky" | "free_text" | "reject"
    duration_s: float = 3.0


BENCHMARK_PROMPTS: list[BenchmarkPrompt] = [
    BenchmarkPrompt("01_stop", "stop", "stop", 2.2),
    BenchmarkPrompt("02_next_slide", "next slide", "fixed", 2.5),
    BenchmarkPrompt("03_previous_slide", "previous slide", "fixed", 2.5),
    BenchmarkPrompt("04_open_chrome", "open chrome", "fixed", 2.5),
    BenchmarkPrompt("05_take_screenshot", "take a screenshot", "fixed", 2.8),
    BenchmarkPrompt("06_volume_up", "volume up", "fixed", 2.5),
    BenchmarkPrompt("07_volume_down", "volume down", "fixed", 2.5),
    BenchmarkPrompt("08_mute", "mute", "fixed", 2.2),
    BenchmarkPrompt("09_scroll_down", "scroll down", "fixed", 2.5),
    BenchmarkPrompt("10_scroll_up", "scroll up", "fixed", 2.5),
    BenchmarkPrompt("11_capture_bg", "capture background", "fixed", 2.8),
    BenchmarkPrompt("12_invisible_mode", "invisible mode", "fixed", 2.8),
    BenchmarkPrompt("13_reappear", "reappear", "fixed", 2.5),
    BenchmarkPrompt("14_open_youtube", "open youtube", "fixed", 2.5),
    BenchmarkPrompt("15_new_tab", "new tab", "fixed", 2.5),
    BenchmarkPrompt("16_risky_close_window", "close window", "risky", 2.8),
    BenchmarkPrompt("17_risky_lock_screen", "lock screen", "risky", 2.8),
    BenchmarkPrompt("18_risky_type_hello", "type hello world", "risky", 3.2),
    BenchmarkPrompt("19_free_search_weather", "search for weather tomorrow", "free_text", 3.5),
    BenchmarkPrompt("20_free_search_music", "search for piano music", "free_text", 3.5),
    BenchmarkPrompt("21_reject_noise", "", "reject", 2.5),
]


def recordings_dir() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home())
    out = Path(appdata) / "GestureVoice" / "benchmark_recordings"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", (text or "").lower())).strip()


def _save_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.astype(np.int16).tobytes())


def _load_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16 kHz 16-bit mono WAV")
        return wf.readframes(wf.getnframes())


def record_samples(out_dir: Path, overwrite: bool = False, only_ids: set[str] | None = None) -> None:
    import sounddevice as sd

    dev_idx, dev_name, native_sr, api_name = _select_best_input_device(sd)
    if dev_idx is None:
        print("ERROR: No active microphone found.")
        return

    print(f"Using microphone: {dev_name} ({api_name}, {native_sr} Hz)")
    print(f"Recordings are saved ONLY locally on this PC in:\n  {out_dir}\n")
    print("Tip: Speak clearly right after 'Recording...' appears. After each clip you can type 'r' to retry.\n")

    prompts = [p for p in BENCHMARK_PROMPTS if not only_ids or p.id in only_ids]
    for idx, item in enumerate(prompts, 1):
        wav_path = out_dir / f"{item.id}.wav"
        if wav_path.exists() and not overwrite and not only_ids:
            print(f"[{idx:02d}/{len(prompts)}] {item.id}: already exists (skip; use --overwrite to redo)")
            continue
        prompt_text = (
            f'Say: "{item.expected}"'
            if item.expected
            else "Stay silent or make background/keyboard noise (should be rejected)"
        )
        while True:
            input(f"[{idx:02d}/{len(prompts)}] Press Enter, then {prompt_text} ({item.duration_s:.1f}s)...")
            print("  Recording...", flush=True)
            audio = sd.rec(
                int(item.duration_s * native_sr),
                samplerate=native_sr,
                channels=1,
                dtype="int16",
                device=dev_idx,
            )
            sd.wait()
            raw = audio.reshape(-1).astype(np.float32)
            raw = raw - float(np.mean(raw)) if raw.size else raw
            resampled = _resample(raw, native_sr, SAMPLE_RATE)
            flat = np.clip(resampled, -32767.0, 32767.0).astype(np.int16)
            peak = int(np.max(np.abs(flat))) if flat.size else 0
            _save_wav(wav_path, flat)
            if item.expected and peak < 300:
                ans = input(f"  Saved {wav_path.name} (peak={peak} — VERY QUIET!). Press 'r' + Enter to retry, or Enter to continue: ").strip().lower()
            else:
                ans = input(f"  Saved {wav_path.name} (peak={peak}). Press Enter for next, or 'r' + Enter to retry: ").strip().lower()
            if ans != "r":
                break
        print()


def evaluate_engine(name: str, recognize_fn, out_dir: Path) -> None:
    total = 0
    correct = 0
    wrong = 0
    rejected = 0
    wrong_risky = 0
    latencies_ms: list[float] = []

    print(f"\n=== Engine: {name} ===")
    for item in BENCHMARK_PROMPTS:
        wav_path = out_dir / f"{item.id}.wav"
        if not wav_path.is_file():
            continue
        raw_pcm = _load_wav(wav_path)
        samples = np.frombuffer(raw_pcm, dtype=np.int16)
        # Apply the exact same preprocessing (DC removal, peak normalization, silence padding)
        # used by GestureVoice's live VoiceWorker pipeline; skip gain boost for near-silence clips.
        peak = int(np.max(np.abs(samples))) if samples.size else 0
        pcm = _prepare_16k_pcm(samples, SAMPLE_RATE, SAMPLE_RATE) if peak > 120 else raw_pcm
        t0 = time.perf_counter()
        res = recognize_fn(pcm, SAMPLE_RATE)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        total += 1

        got_text = _norm(res.text) if (not res.is_unclear and res.text) else ""
        expected_norm = _norm(item.expected)

        if not expected_norm:
            # Non-command sample: correct if rejected
            if res.is_unclear or not got_text:
                correct += 1
                verdict = "PASS (rejected)"
            else:
                wrong += 1
                if is_risky_command(got_text):
                    wrong_risky += 1
                verdict = f'WRONG (triggered "{got_text}")'
        else:
            if res.is_unclear or not got_text:
                rejected += 1
                detail = f'heard="{res.text}" conf={res.confidence:.2f}' if res.text else (res.error or "unclear/silence")
                verdict = f"REJECTED ({detail})"
            elif got_text == expected_norm:
                correct += 1
                verdict = f"CORRECT (conf={res.confidence:.2f})"
            else:
                wrong += 1
                if is_risky_command(got_text):
                    wrong_risky += 1
                verdict = f'WRONG (got "{got_text}" conf={res.confidence:.2f})'

        print(f"  {item.id:24s} | exp={expected_norm or '<silence>':28s} | {dt_ms:6.1f} ms | {verdict}")

    if total == 0:
        print("  No local recordings found. Run with --record first.")
        return

    acc_pct = (correct / total) * 100.0
    avg_ms = sum(latencies_ms) / len(latencies_ms)
    max_ms = max(latencies_ms)
    print("\n--- Summary ---")
    print(f"  Evaluated      : {total}")
    print(f"  Correct        : {correct}/{total} ({acc_pct:.1f}%)  [target >= 95.0%]")
    print(f"  Wrong          : {wrong}")
    print(f"  Rejected       : {rejected}")
    print(f"  Wrong Risky    : {wrong_risky}  [target = 0]")
    print(f"  Average Delay  : {avg_ms:.1f} ms ({avg_ms / 1000.0:.3f} s)  [target < 1.000 s]")
    print(f"  Slowest Delay  : {max_ms:.1f} ms ({max_ms / 1000.0:.3f} s)")
    passed = acc_pct >= 95.0 and wrong_risky == 0 and avg_ms < 1000.0
    print(f"  Target Check   : {'PASS' if passed else 'NEEDS TUNING'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="GestureVoice local-only voice recognition benchmark.")
    parser.add_argument("--record", action="store_true", help="Record the 20 commands locally on this PC.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing local recordings.")
    parser.add_argument("--only", nargs="+", default=None, help="Re-record only specific prompt IDs (e.g. 01_stop 04_open_chrome).")
    parser.add_argument("--run", action="store_true", help="Run benchmark on saved local recordings.")
    parser.add_argument("--list", action="store_true", help="List benchmark prompts and local recording status.")
    parser.add_argument("--language", default="English (US)", help="Offline Vosk language (default: English (US)).")
    parser.add_argument(
        "--include-online",
        action="store_true",
        help="Also benchmark OpenAI Whisper API backup (sends saved clips to OpenAI using your CredMan key).",
    )
    args = parser.parse_args()

    out_dir = recordings_dir()
    if args.list or (not args.record and not args.run):
        print(f"Local recordings folder: {out_dir}")
        for item in BENCHMARK_PROMPTS:
            exists = "RECORDED" if (out_dir / f"{item.id}.wav").is_file() else "missing"
            print(f"  [{exists:8s}] {item.id:24s} ({item.category:9s}) -> {item.expected or '<silence/noise>'}")
        if not args.record and not args.run:
            print("\nRun with --record to capture your voice locally, then --run to benchmark.")
        return 0

    if args.record:
        record_samples(out_dir, overwrite=args.overwrite, only_ids=set(args.only) if args.only else None)

    if args.run:
        vosk_engine = VoskOfflineRecognizer(language=args.language)
        t0 = time.perf_counter()
        ok, err = vosk_engine.load()
        load_ms = (time.perf_counter() - t0) * 1000.0
        if not ok:
            print(f"ERROR loading offline Vosk model: {err}")
            return 1
        print(f"Loaded offline Vosk model ({args.language}) in {load_ms:.0f} ms.")
        try:
            evaluate_engine(f"Offline (Vosk — {args.language})", vosk_engine.recognize_pcm, out_dir)
        finally:
            vosk_engine.close()

        if args.include_online:
            backup = OpenAIWhisperOnlineBackup()
            if not backup.has_credentials():
                print("\nSkipping online backup: no OpenAI API key saved in Windows Credential Manager.")
            else:
                evaluate_engine(
                    f"Online Backup ({backup.provider_name})",
                    lambda pcm, sr: backup.transcribe(
                        pcm, language=args.language, user_consented=True, sample_rate=sr
                    ),
                    out_dir,
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
