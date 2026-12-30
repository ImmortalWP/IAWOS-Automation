# training/record_voice_test.py
# Measures speech recognition on YOUR voice and microphone, through the app's own recording code.
#
#   python training/record_voice_test.py                        record 12 commands, then score them
#   python training/record_voice_test.py --score small.en large-v3    rescore the saved recordings
#
# Recordings stay on this computer in data/voice_test/ (ignored by git).

import argparse
import json
import os
import sys
import time
import wave

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.asr import BLOCK_SECONDS, ASRModule
from core.nlp import normalize_text

VOICE_DIR = os.path.join(PROJECT_ROOT, "data", "voice_test")
SAMPLE_RATE = 16000
PHRASES = [
    "open youtube",
    "start study session",
    "pause study session",
    "stop study session",
    "open visual studio code",
    "close notepad",
    "take a screenshot",
    "increase volume",
    "search google for machine learning",
    "create a study note about operating systems",
    "remind me to study in ten minutes",
    "open github",
]


def clip_path(i: int) -> str:
    return os.path.join(VOICE_DIR, f"{i + 1:02d}.wav")


def save_wav(path: str, audio: np.ndarray) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())


def load_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def word_errors(said: str, heard: str) -> int:
    """Word-level edit distance."""
    ref, hyp = said.split(), heard.split()
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row = row, [i]
        for j, h in enumerate(hyp, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (r != h)))
    return row[-1]


def make_asr(model: str, config: dict) -> ASRModule:
    return ASRModule(
        model_size=model,
        device=config.get("whisper_device", "cpu"),
        compute_type=config.get("whisper_compute_type", "int8"),
        beam_size=int(config.get("whisper_beam_size", 5)),
        vad_filter=bool(config.get("whisper_vad_filter", True)),
        no_speech_threshold=float(config.get("whisper_no_speech_threshold", 0.6)),
        input_device=config.get("microphone"),
    )


def record(asr: ASRModule) -> None:
    os.makedirs(VOICE_DIR, exist_ok=True)
    print("\nPress Enter, wait for the 'Listening' line, then speak normally. Recording stops by itself.\n")
    for i, phrase in enumerate(PHRASES):
        input(f"[{i + 1}/{len(PHRASES)}] Press Enter, then say: \"{phrase}\" ")
        audio = asr.record_audio(10)
        if audio is None:
            print("    Nothing was recorded. Check the microphone.")
            continue
        save_wav(clip_path(i), audio)
        n = int(SAMPLE_RATE * BLOCK_SECONDS)
        loudest = max(float(np.sqrt(np.mean(audio[k:k + n] ** 2))) for k in range(0, audio.size, n))
        note = "  <- very quiet, move closer" if loudest < 0.01 else ""
        print(f"    saved {audio.size / SAMPLE_RATE:.1f} s, loudest level {loudest:.3f}{note}")


def score(asr: ASRModule, name: str) -> None:
    if not asr.is_available:
        print(f"\n{name}: could not be loaded.")
        return
    errors = words = clips = 0
    seconds = 0.0
    print(f"\n=== {name} ===")
    for i, phrase in enumerate(PHRASES):
        if not os.path.exists(clip_path(i)):
            continue
        t0 = time.perf_counter()
        heard = normalize_text(asr.transcribe(load_wav(clip_path(i))))
        seconds += time.perf_counter() - t0
        said = normalize_text(phrase)
        wrong = word_errors(said, heard)
        errors, words, clips = errors + wrong, words + len(said.split()), clips + 1
        print(f"  [{'ok' if wrong == 0 else 'XX'}] said: {said} | heard: {heard or '(nothing)'}")
    if clips:
        print(f"  {name}: word error rate {errors / words * 100:.1f}% over {clips} commands, {seconds / clips:.1f} s per command")
    else:
        print("  No recordings found. Run this script without --score first.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", nargs="+", metavar="MODEL", help="score saved recordings with these models")
    args = ap.parse_args()
    with open(os.path.join(PROJECT_ROOT, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    if args.score:
        for name in args.score:
            score(make_asr(name, config), name)
        return
    name = config.get("whisper_model", "small.en")
    asr = make_asr(name, config)
    if not asr.is_available:
        sys.exit("Whisper did not load, so nothing can be measured.")
    record(asr)
    score(asr, name)


if __name__ == "__main__":
    main()
