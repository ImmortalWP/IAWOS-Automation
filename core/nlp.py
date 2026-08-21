# core/nlp.py — NLP Text Normalizer + BERT Sentence Encoder
# Cleans raw transcript text and produces 384-dim semantic embeddings

import re
from sentence_transformers import SentenceTransformer

# Filler words to strip from commands
FILLER_WORDS = {"um", "uh", "er", "like", "you", "know", "basically", "literally"}


class NLPProcessor:
    def __init__(self):
        print("[NLP] Loading BERT sentence encoder...")
        # all-MiniLM-L6-v2 — 384-dim embeddings, fast on CPU
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        print("[NLP] BERT encoder loaded.")

    def normalize(self, text: str) -> str:
        """Clean raw transcript text."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)         # Remove punctuation
        tokens = text.split()
        tokens = [t for t in tokens if t not in FILLER_WORDS]
        return " ".join(tokens)

    def get_embedding(self, text: str):
        """Get 384-dim BERT semantic embedding vector."""
        return self.encoder.encode(text, convert_to_numpy=True)

    def process(self, raw_text: str):
        """Full NLP pipeline: normalize + embed."""
        normalized = self.normalize(raw_text)
        embedding = self.get_embedding(normalized)
        return normalized, embedding
