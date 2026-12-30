# main.py — IAWOS Entry Point
# Pipeline:
#   Voice/Text -> Whisper ASR -> Text Preprocessing -> BERT Intent Classification
#   -> Entity Extraction -> Workflow Selection -> Command Execution -> Voice/Text Response

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from database.db import init_db

DEFAULT_CONFIG = {
    "whisper_model": "small.en",
    "whisper_device": "cpu",
    "whisper_compute_type": "int8",
    "tts_enabled": True,
    "tts_rate": 185,
    "bert_confidence_threshold": 0.45,
    "vscode_path": "code",
    "notion_path": "notion",
    "winword_path": "winword",
    "chrome_path": "chrome",
    "project_folder": os.path.expanduser("~/Desktop/Projects"),
    "study_folder": os.path.expanduser("~/Desktop/Study"),
    "assignment_folder": os.path.expanduser("~/Desktop/Assignments"),
    "downloads_folder": os.path.expanduser("~/Downloads"),
    "lms_url": "https://classroom.google.com",
    "docs_url": "https://docs.python.org/3/",
    "scholar_url": "https://scholar.google.com",
    "youtube_url": "https://youtube.com",
    "gmail_url": "https://mail.google.com",
    "chatgpt_url": "https://chatgpt.com",
    "google_url": "https://google.com",
    "assignment_checklist": [
        "Read assignment requirements carefully",
        "Gather all references and resources",
        "Create a document outline",
        "Write the first draft",
        "Proofread and format",
        "Submit before deadline",
    ],
}


def load_config(path: str = "config.json") -> dict:
    config_path = os.path.join(PROJECT_ROOT, path)
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        return {**DEFAULT_CONFIG, **loaded}
    except FileNotFoundError:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        return dict(DEFAULT_CONFIG)


def save_config(config: dict, path: str = "config.json") -> None:
    config_path = os.path.join(PROJECT_ROOT, path)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def main():
    print("=" * 60)
    print("  IAWOS — Intelligent AI Windows Operating System")
    print("  Desktop Voice Assistant (BERT + Whisper + Playwright)")
    print("=" * 60)

    print("\n[1/6] Initializing database...")
    init_db()

    print("[2/6] Loading configuration...")
    config = load_config()
    config_path = os.path.join(PROJECT_ROOT, "config.json")

    asr = None
    whisper_model = config.get("whisper_model", "small.en")
    print(f"[3/6] Loading ASR module ({whisper_model})...")
    try:
        from core.asr import ASRModule
        asr = ASRModule(
            model_size=whisper_model,
            device=config.get("whisper_device", "cpu"),
            compute_type=config.get("whisper_compute_type", "int8"),
            beam_size=int(config.get("whisper_beam_size", 5)),
            vad_filter=bool(config.get("whisper_vad_filter", True)),
            no_speech_threshold=float(config.get("whisper_no_speech_threshold", 0.6)),
        )
    except Exception as e:
        print(f"[ASR] Unavailable ({e}). Text input still available.")

    print("[4/6] Loading NLP processor...")
    nlp = None
    try:
        from core.nlp import NLPProcessor
        nlp = NLPProcessor()
    except Exception as e:
        print(f"[NLP] Fallback to normalization-only ({e}).")

    print("[5/6] Loading Hybrid BERT Intent Classifier, TTS & Orchestrator...")
    classifier = None
    try:
        from core.classifier import IntentClassifier
        classifier = IntentClassifier(
            model_dir=os.path.join(PROJECT_ROOT, "models"),
            bert_confidence_threshold=float(config.get("bert_confidence_threshold", 0.45)),
        )
    except Exception as e:
        print(f"[Classifier] Failed to load: {e}")

    tts = None
    try:
        from core.tts import TTSModule
        tts = TTSModule(
            enabled=bool(config.get("tts_enabled", True)),
            rate=int(config.get("tts_rate", 185)),
        )
    except Exception as e:
        print(f"[TTS] Disabled ({e}).")

    orchestrator = None
    try:
        from core.automation import AutomationEngine
        from core.orchestrator import WorkflowOrchestrator
        engine = AutomationEngine(config=config)
        orchestrator = WorkflowOrchestrator(automation_engine=engine, tts=tts)
    except Exception as e:
        print(f"[Orchestrator] Failed to load: {e}")

    print("\n[6/6] Launching desktop application...")
    print("[IAWOS] System ready.\n")
    try:
        from gui.main_window import create_app
        app = create_app(
            asr=asr,
            nlp=nlp,
            classifier=classifier,
            orchestrator=orchestrator,
            config=config,
            config_path=config_path,
        )
        app.mainloop()
    except ImportError as e:
        print(f"[GUI] customtkinter not installed ({e}). Falling back to CLI mode...")
        _run_cli_mode(asr, nlp, classifier, orchestrator)


def _run_cli_mode(asr, nlp, classifier, orchestrator):
    print("[IAWOS] CLI Mode -- Type commands or press Enter to speak.\n")
    while True:
        try:
            mode = input("Command (Enter=voice, q=quit): ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if mode.lower() in ("q", "quit", "exit"):
            print("[IAWOS] Goodbye.")
            break
        if mode == "":
            if asr is None or not asr.is_available:
                print("[IAWOS] Voice not available. Type a command instead.")
                continue
            raw_text = asr.listen_and_transcribe(duration=6)
        else:
            raw_text = mode
        if not raw_text:
            continue
        if nlp:
            normalized, embedding = nlp.process(raw_text)
            entities = nlp.extract_entities(normalized, raw_text=raw_text)
        else:
            from core.nlp import extract_entities, normalize_text
            normalized = normalize_text(raw_text)
            embedding = None
            entities = extract_entities(normalized, raw_text=raw_text)

        if not classifier:
            print("[Pipeline] No classifier loaded.")
            continue
        intent, conf, method = classifier.predict(normalized, embedding, return_method=True)
        print(f"[Pipeline] Intent={intent} ({conf:.2f}, via {method}) | Entities={entities}")
        if orchestrator:
            orchestrator.dispatch(intent, conf, raw_text, entities=entities)


if __name__ == "__main__":
    main()
