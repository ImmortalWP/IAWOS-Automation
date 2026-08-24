import os
import sys
import pandas as pd
import jiwer
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.asr import ASRModule

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "asr_test")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "training", "results")

def main():
    metadata_path = os.path.join(DATA_DIR, "metadata.csv")
    if not os.path.exists(metadata_path):
        print(f"Error: {metadata_path} not found. Run generate_asr_data.py first.")
        return

    print("Loading metadata...")
    df = pd.read_csv(metadata_path)
    
    print("\nLoading ASR Module (large-v3)...")
    # Initialize the same way main.py does
    asr = ASRModule(model_size="large-v3", device="cpu", compute_type="int8")
    
    if not asr.is_available:
        print("ASR model failed to load. Cannot evaluate.")
        return

    results = []
    ground_truths = []
    hypotheses = []

    print("\nStarting Evaluation...")
    for idx, row in df.iterrows():
        filename = row["filename"]
        truth = row["text"]
        filepath = os.path.join(DATA_DIR, filename)
        
        # faster-whisper natively supports file paths
        segments, info = asr.model.transcribe(
            filepath,
            language="en",
            beam_size=5,
            vad_filter=True
        )
        segs = list(segments)
        transcript = " ".join([seg.text for seg in segs]).strip().lower()
        
        # Remove punctuation for fair WER calculation
        import string
        truth_clean = truth.translate(str.maketrans('', '', string.punctuation)).lower()
        transcript_clean = transcript.translate(str.maketrans('', '', string.punctuation)).lower()
        
        # Handle empty transcripts which can cause issues with jiwer
        if not transcript_clean:
            transcript_clean = "<empty>"
            
        ground_truths.append(truth_clean)
        hypotheses.append(transcript_clean)
        
        wer = jiwer.wer(truth_clean, transcript_clean)
        
        results.append({
            "filename": filename,
            "ground_truth": truth_clean,
            "prediction": transcript_clean,
            "wer": wer
        })
        print(f"[{idx+1}/{len(df)}] WER: {wer:.2f} | Truth: '{truth_clean}' -> Pred: '{transcript_clean}'")

    # Compute overall metrics
    overall_wer = jiwer.wer(ground_truths, hypotheses)
    overall_mer = jiwer.mer(ground_truths, hypotheses)
    overall_wil = jiwer.wil(ground_truths, hypotheses)
    accuracy = 1.0 - overall_wer

    # Save detailed results
    results_df = pd.DataFrame(results)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "asr_detailed_results.csv")
    results_df.to_csv(csv_path, index=False)
    
    # Save text report
    report_path = os.path.join(RESULTS_DIR, "asr_evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("IAWOS -- Whisper ASR Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Model Size: large-v3\n")
        f.write(f"Dataset: Synthetic audio (gTTS) based on {len(df)} commands\n\n")
        f.write("OVERALL METRICS:\n")
        f.write(f"  Word Error Rate (WER): {overall_wer:.2%}\n")
        f.write(f"  Word Accuracy (1-WER): {accuracy:.2%}\n")
        f.write(f"  Match Error Rate (MER): {overall_mer:.2%}\n")
        f.write(f"  Word Info Lost (WIL): {overall_wil:.2%}\n\n")
        
        f.write("DETAILED ERRORS (WER > 0):\n")
        f.write("-" * 50 + "\n")
        for res in results:
            if res['wer'] > 0:
                f.write(f"File: {res['filename']}\n")
                f.write(f"  Truth: {res['ground_truth']}\n")
                f.write(f"  Pred:  {res['prediction']}\n")
                f.write(f"  WER:   {res['wer']:.2%}\n\n")
                
    print(f"\nEvaluation Complete!")
    print(f"Overall Word Error Rate (WER): {overall_wer:.2%}")
    print(f"Overall Accuracy: {accuracy:.2%}")
    print(f"Reports saved to {RESULTS_DIR}/")

if __name__ == "__main__":
    main()
