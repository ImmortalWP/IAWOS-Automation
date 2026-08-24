import os
import sys
import pandas as pd
from gtts import gTTS

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw_commands.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "asr_test")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Loading data from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    
    # Randomly sample 20 commands for evaluation to keep it fast
    df_sample = df.sample(n=20, random_state=42).reset_index(drop=True)
    
    metadata = []
    
    print("Generating synthetic audio using gTTS...")
    for idx, row in df_sample.iterrows():
        text = row["text"]
        label = row["label"]
        
        # Clean text
        clean_text = text.lower().strip()
        filename = f"sample_{idx:03d}.mp3"
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        # Generate speech
        tts = gTTS(text=clean_text, lang='en')
        tts.save(filepath)
        
        metadata.append({
            "filename": filename,
            "text": clean_text,
            "label": label
        })
        print(f"[{idx+1}/20] Saved {filename} - '{clean_text}'")
        
    metadata_df = pd.DataFrame(metadata)
    metadata_path = os.path.join(OUTPUT_DIR, "metadata.csv")
    metadata_df.to_csv(metadata_path, index=False)
    print(f"Data generation complete. Metadata saved to {metadata_path}")

if __name__ == "__main__":
    main()
