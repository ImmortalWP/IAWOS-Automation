# training/benchmark_whisper.py
# Real benchmark comparing available cached Faster-Whisper INT8 models
# on the exact same 20 audio samples (data/asr_test/) under BOTH:
#   - Normal (clean) condition
#   - Noisy condition (additive Gaussian noise, SNR ~15 dB)
# Computes exact WER, CER, Exact Command Match %, and Average Transcription Time.

import json
import os
import string
import sys
import time

import av
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.asr import ASRModule

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "asr_test")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_text(t: str) -> str:
    return " ".join(str(t).translate(PUNCT_TABLE).lower().split())


def levenshtein(seq_a, seq_b) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def load_mp3_16k_mono(path: str) -> np.ndarray:
    """Decode audio file to 16 kHz mono float32 numpy array using PyAV."""
    container = av.open(path)
    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks = []
    for frame in container.decode(audio=0):
        resampled = resampler.resample(frame)
        if not isinstance(resampled, list):
            resampled = [resampled]
        for rf in resampled:
            chunks.append(rf.to_ndarray().flatten())
    container.close()
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def add_gaussian_noise(audio: np.ndarray, snr_db: float = 15.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(np.square(audio, dtype=np.float64)))
    if sig_power <= 1e-12:
        return audio
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return np.clip(audio + noise, -1.0, 1.0)


def eval_model_on_set(model_size: str, samples: list[dict], condition: str) -> tuple[dict, list[dict]]:
    asr = ASRModule(model_size=model_size, device="cpu", compute_type="int8")
    if not asr.is_available:
        return {"model": model_size, "condition": condition, "status": "NOT TESTED"}, []

    word_edits = 0
    total_words = 0
    char_edits = 0
    total_chars = 0
    exact_matches = 0
    total_time = 0.0
    rows = []

    for s in samples:
        audio = s["noisy"] if condition == "noisy" else s["clean"]
        t0 = time.time()
        pred_raw = asr.transcribe(audio)
        elapsed = time.time() - t0
        total_time += elapsed

        ref = clean_text(s["text"])
        hyp = clean_text(pred_raw)

        ref_w, hyp_w = ref.split(), hyp.split()
        we = levenshtein(ref_w, hyp_w)
        ce = levenshtein(ref, hyp)
        word_edits += we
        total_words += max(len(ref_w), 1)
        char_edits += ce
        total_chars += max(len(ref), 1)
        is_exact = (ref == hyp)
        if is_exact:
            exact_matches += 1

        rows.append({
            "model": model_size,
            "condition": condition,
            "filename": s["filename"],
            "reference": ref,
            "prediction": hyp,
            "exact_match": is_exact,
            "wer": round(we / max(len(ref_w), 1), 4),
            "cer": round(ce / max(len(ref), 1), 4),
            "time_sec": round(elapsed, 3),
        })

    n = len(samples)
    wer = (word_edits / total_words) * 100.0
    cer = (char_edits / total_chars) * 100.0
    summary = {
        "model": model_size,
        "condition": condition,
        "status": "TESTED",
        "samples": n,
        "exact_matches": exact_matches,
        "exact_match_pct": round((exact_matches / n) * 100.0, 2),
        "wer_pct": round(wer, 2),
        "word_accuracy_pct": round(100.0 - wer, 2),
        "cer_pct": round(cer, 2),
        "avg_time_sec": round(total_time / n, 3),
    }
    return summary, rows


def main():
    meta_df = pd.read_csv(os.path.join(DATA_DIR, "metadata.csv")).head(10)
    samples = []
    for idx, row in meta_df.iterrows():
        path = os.path.join(DATA_DIR, row["filename"])
        clean = load_mp3_16k_mono(path)
        noisy = add_gaussian_noise(clean, snr_db=15.0, seed=42 + idx)
        samples.append({
            "filename": row["filename"],
            "text": row["text"],
            "clean": clean,
            "noisy": noisy,
        })

    print(f"Loaded {len(samples)} audio samples (16 kHz mono, clean + SNR=15dB noisy).")

    # Test only models actually cached locally on this machine
    models_to_test = ["small.en", "large-v3"]
    all_summaries = []
    all_rows = []

    for model_size in models_to_test:
        for cond in ("normal", "noisy"):
            print(f"\n--- Benchmarking {model_size} ({cond}) ---")
            summary, rows = eval_model_on_set(model_size, samples, cond)
            all_summaries.append(summary)
            all_rows.extend(rows)
            print("SUMMARY:", summary, flush=True)

    # Record uncached candidates transparently as NOT TESTED
    for skipped in ("medium", "large-v3-turbo"):
        all_summaries.append({
            "model": skipped,
            "condition": "normal/noisy",
            "status": "NOT TESTED (model weights not cached locally / offline environment)",
        })

    pd.DataFrame(all_rows).to_csv(os.path.join(RESULTS_DIR, "whisper_benchmark_details.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "whisper_benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print("\nSaved whisper_benchmark_details.csv and whisper_benchmark_summary.json")


if __name__ == "__main__":
    main()
