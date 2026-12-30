# training/evaluate_asr.py
# Evaluates Whisper ASR on data/asr_test/ using model configured in config.json
# (or overridden via --model).

import argparse
import json
import os
import string
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.asr import ASRModule

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "asr_test")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "training", "results")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.json")


def _load_configured_model() -> str:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("whisper_model", "small.en")
    except Exception:
        return "small.en"


def main():
    parser = argparse.ArgumentParser(description="Evaluate IAWOS Whisper ASR model")
    parser.add_argument("--model", default=None, help="Whisper model size override (e.g. small.en, large-v3)")
    args = parser.parse_args()

    try:
        import jiwer
    except ImportError:
        print("Error: jiwer not installed. Run: pip install jiwer")
        return

    metadata_path = os.path.join(DATA_DIR, "metadata.csv")
    if not os.path.exists(metadata_path):
        print(f"Error: {metadata_path} not found. Run generate_asr_data.py first.")
        return

    model_size = args.model or _load_configured_model()
    print(f"Loading metadata from {metadata_path}...")
    df = pd.read_csv(metadata_path)

    print(f"\nLoading ASR Module ({model_size})...")
    asr = ASRModule(model_size=model_size, device="cpu", compute_type="int8")
    if not asr.is_available:
        print("ASR model failed to load. Cannot evaluate.")
        return

    results = []
    ground_truths = []
    hypotheses = []
    punct_table = str.maketrans("", "", string.punctuation)

    print("\nStarting Evaluation...")
    for idx, row in df.iterrows():
        filename = row["filename"]
        truth = str(row["text"])
        filepath = os.path.join(DATA_DIR, filename)

        transcript = asr.transcribe(filepath)
        truth_clean = truth.translate(punct_table).lower().strip()
        transcript_clean = transcript.translate(punct_table).lower().strip() or "<empty>"

        ground_truths.append(truth_clean)
        hypotheses.append(transcript_clean)
        wer = jiwer.wer(truth_clean, transcript_clean)

        results.append({
            "filename": filename,
            "ground_truth": truth_clean,
            "prediction": transcript_clean,
            "wer": wer,
        })
        print(f"[{idx + 1}/{len(df)}] WER: {wer:.2f} | Truth: '{truth_clean}' -> Pred: '{transcript_clean}'")

    overall_wer = jiwer.wer(ground_truths, hypotheses)
    overall_mer = jiwer.mer(ground_truths, hypotheses)
    overall_wil = jiwer.wil(ground_truths, hypotheses)
    accuracy = 1.0 - overall_wer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.DataFrame(results).to_csv(os.path.join(RESULTS_DIR, "asr_detailed_results.csv"), index=False)

    report_path = os.path.join(RESULTS_DIR, "asr_evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("IAWOS -- Whisper ASR Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Model Size: {model_size}\n")
        f.write(f"Dataset: Synthetic audio (gTTS) based on {len(df)} commands\n\n")
        f.write("OVERALL METRICS:\n")
        f.write(f"  Word Error Rate (WER): {overall_wer:.2%}\n")
        f.write(f"  Word Accuracy (1-WER): {accuracy:.2%}\n")
        f.write(f"  Match Error Rate (MER): {overall_mer:.2%}\n")
        f.write(f"  Word Info Lost (WIL): {overall_wil:.2%}\n\n")
        f.write("DETAILED ERRORS (WER > 0):\n")
        f.write("-" * 50 + "\n")
        for res in results:
            if res["wer"] > 0:
                f.write(f"File: {res['filename']}\n")
                f.write(f"  Truth: {res['ground_truth']}\n")
                f.write(f"  Pred:  {res['prediction']}\n")
                f.write(f"  WER:   {res['wer']:.2%}\n\n")

    print(f"\nEvaluation Complete! Model={model_size} | WER={overall_wer:.2%} | Accuracy={accuracy:.2%}")
    print(f"Reports saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
