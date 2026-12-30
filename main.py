# main.py — IAWOS Entry Point
# Pipeline:
#   Voice/Text -> Whisper ASR -> Text Preprocessing -> BERT Intent Classification
#   -> Entity Extraction -> Workflow Selection -> Command Execution -> Voice/Text Response

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from database.db import init_db, repair_sessions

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


def load_language(config: dict):
    """Load what understands a command. Returns (nlp, classifier); a part that fails is None."""
    print("[Models] Loading NLP processor and hybrid BERT intent classifier...")
    nlp = None
    try:
        from core.nlp import NLPProcessor
        nlp = NLPProcessor()
    except Exception as e:
        print(f"[NLP] Fallback to normalization-only ({e}).")

    classifier = None
    try:
        from core.classifier import IntentClassifier
        classifier = IntentClassifier(
            model_dir=os.path.join(PROJECT_ROOT, "models"),
            bert_confidence_threshold=float(config.get("bert_confidence_threshold", 0.45)),
        )
    except Exception as e:
        print(f"[Classifier] Failed to load: {e}")
    return nlp, classifier


def load_voice(config: dict):
    """Load Whisper. Returns None when voice input cannot be used."""
    whisper_model = config.get("whisper_model", "small.en")
    print(f"[Models] Loading ASR module ({whisper_model})...")
    try:
        from core.asr import ASRModule
        return ASRModule(
            model_size=whisper_model,
            device=config.get("whisper_device", "cpu"),
            compute_type=config.get("whisper_compute_type", "int8"),
            beam_size=int(config.get("whisper_beam_size", 5)),
            vad_filter=bool(config.get("whisper_vad_filter", True)),
            no_speech_threshold=float(config.get("whisper_no_speech_threshold", 0.6)),
            input_device=config.get("microphone"),
        )
    except Exception as e:
        print(f"[ASR] Unavailable ({e}). Text input still available.")
        return None


def main():
    print("=" * 60)
    print("  IAWOS — Intelligent AI Windows Operating System")
    print("  Desktop Voice Assistant (BERT + Whisper + Playwright)")
    print("=" * 60)

    print("\n[1/4] Initializing database...")
    init_db()
    repaired = repair_sessions()
    if repaired:
        print(f"[DB] Corrected the times of {repaired} session(s) that were never closed.")

    print("[2/4] Loading configuration...")
    config = load_config()
    config_path = os.path.join(PROJECT_ROOT, "config.json")

    print("[3/4] Loading TTS & Orchestrator...")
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

    print("\n[4/4] Launching desktop application. The AI models load behind the window.\n")
    try:
        from gui.main_window import create_app
    except ImportError as e:
        print(f"[GUI] Failed to import GUI dependencies ({e}). Falling back to CLI mode...")
        nlp, classifier = load_language(config)
        _run_cli_mode(load_voice(config), nlp, classifier, orchestrator)
        return
    app = create_app(
        orchestrator=orchestrator,
        config=config,
        config_path=config_path,
        load_language=lambda: load_language(config),
        load_voice=lambda: load_voice(config),
    )
    app.mainloop()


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
    if orchestrator:
        orchestrator.shutdown()


if __name__ == "__main__":
    main()
