# main.py — IAWOS Entry Point
# Launches the desktop application with full pipeline:
#   Voice/Text → Whisper ASR → NLP → Intent Classifier → Orchestrator → Automation

import json
import sys
import os

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database.db import init_db


def load_config(path="config.json"):
    """Load user device configuration."""
    config_path = os.path.join(os.path.dirname(__file__), path)
    try:
        with open(config_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print("[Config] config.json not found. Creating default config...")
        default = {
            "vscode_path": "code",
            "notion_path": "notion",
            "winword_path": "winword",
            "project_folder": os.path.expanduser("~/Desktop/Projects"),
            "assignment_folder": os.path.expanduser("~/Desktop/Assignments"),
            "lms_url": "https://classroom.google.com",
            "docs_url": "https://docs.python.org/3/",
            "assignment_checklist": [
                "Read requirements carefully",
                "Gather all references",
                "Create document outline",
                "Write first draft",
                "Proofread and submit"
            ]
        }
        with open(config_path, "w") as f:
            json.dump(default, f, indent=2)
        return default


def main():
    print("=" * 56)
    print("  IAWOS — Intelligent Academic Workflow System")
    print("  Desktop Application")
    print("=" * 56)

    # ── Step 1: Initialize database ──
    print("\n[1/5] Initializing database...")
    init_db()

    # ── Step 2: Load config ──
    print("[2/5] Loading configuration...")
    config = load_config()
    print("[Config] Configuration loaded.")

    # ── Step 3: Initialize pipeline modules ──
    # Each module loads independently — failures are non-fatal for the GUI

    # ASR (Whisper)
    asr = None
    print("[3/5] Loading ASR module...")
    try:
        from core.asr import ASRModule
        asr = ASRModule(model_size="large-v3", device="cpu", compute_type="int8")
        # #region agent log
        import json as _json, time as _time
        open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": "A", "location": "main.py:asr_init", "message": "ASR constructed in main", "data": {"asr_is_none": asr is None, "available": bool(asr and asr.is_available)}, "timestamp": int(_time.time() * 1000)}) + "\n")
        # #endregion
    except ImportError as e:
        print("[ASR] faster-whisper not installed. Voice input disabled.")
        print("[ASR] Install: pip install faster-whisper sounddevice")
        # #region agent log
        import json as _json, time as _time
        open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": "A", "location": "main.py:asr_init", "message": "ASR ImportError", "data": {"error": str(e)}, "timestamp": int(_time.time() * 1000)}) + "\n")
        # #endregion
    except Exception as e:
        print(f"[ASR] Failed to load: {e}")
        print("[ASR] Voice input disabled. Text input still available.")
        # #region agent log
        import json as _json, time as _time
        open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8").write(_json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": "A", "location": "main.py:asr_init", "message": "ASR init exception", "data": {"error": str(e), "error_type": type(e).__name__}, "timestamp": int(_time.time() * 1000)}) + "\n")
        # #endregion

    # NLP
    nlp = None
    print("[4/5] Loading NLP processor...")
    try:
        from core.nlp import NLPProcessor
        nlp = NLPProcessor()
    except ImportError:
        print("[NLP] sentence-transformers not installed. Using basic text processing.")
        print("[NLP] Install: pip install sentence-transformers")
    except Exception as e:
        print(f"[NLP] Failed to load: {e}")

    # Classifier
    classifier = None
    try:
        from core.classifier import IntentClassifier
        classifier = IntentClassifier(
            model_dir=os.path.join(os.path.dirname(__file__), "models")
        )
    except Exception as e:
        print(f"[Classifier] Failed to load: {e}")

    # Automation + Orchestrator
    orchestrator = None
    try:
        from core.automation import AutomationEngine
        from core.orchestrator import WorkflowOrchestrator
        engine = AutomationEngine(config=config)
        orchestrator = WorkflowOrchestrator(automation_engine=engine)
    except Exception as e:
        print(f"[Orchestrator] Failed to load: {e}")

    # ── Step 5: Launch GUI ──
    print("\n[5/5] Launching desktop application...")
    print("[IAWOS] System ready.\n")

    try:
        from gui.main_window import create_app
        app = create_app(
            asr=asr,
            nlp=nlp,
            classifier=classifier,
            orchestrator=orchestrator
        )
        app.mainloop()
    except ImportError as e:
        print(f"\n[GUI] customtkinter not installed: {e}")
        print("[GUI] Install: pip install customtkinter")
        print("[GUI] Falling back to CLI mode...\n")
        _run_cli_mode(asr, nlp, classifier, orchestrator)


def _run_cli_mode(asr, nlp, classifier, orchestrator):
    """Fallback CLI mode when GUI dependencies are missing."""
    print("[IAWOS] CLI Mode -- Type commands or press Enter to speak.\n")

    while True:
        try:
            mode = input("Command (Enter=voice, q=quit): ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if mode.lower() in ("q", "quit", "exit"):
            print("[IAWOS] Goodbye.")
            break

        # Get text from voice or keyboard
        if mode == "":
            if asr is None or not asr.is_available:
                print("[IAWOS] Voice not available. Type a command instead.")
                continue
            raw_text = asr.listen_and_transcribe(duration=6)
        else:
            raw_text = mode.lower()

        if not raw_text:
            print("[IAWOS] No command detected.")
            continue

        # NLP
        if nlp:
            normalized, embedding = nlp.process(raw_text)
        else:
            normalized = raw_text.lower()
            embedding = None

        print(f"[Pipeline] Normalized: '{normalized}'")

        # Classify
        if classifier:
            intent, confidence = classifier.predict(normalized, embedding)
        else:
            print("[Pipeline] No classifier loaded.")
            continue

        # Dispatch
        if intent == "UNKNOWN":
            print(f"[IAWOS] Could not determine intent. Try rephrasing.")
            continue

        if orchestrator:
            orchestrator.dispatch(intent, confidence, raw_text)


if __name__ == "__main__":
    main()
