"""IAWOS End-to-End Pipeline Test — validates the full command pipeline."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("  IAWOS -- End-to-End Pipeline Test")
print("=" * 60)

# 1. Load config
print("\n[1] Loading config...")
with open("config.json") as f:
    config = json.load(f)
print("    OK")

# 2. Init DB
print("[2] Init database...")
from database.db import init_db
init_db()

# 3. Init NLP
print("[3] Loading NLP...")
from core.nlp import NLPProcessor
nlp = NLPProcessor()

# 4. Init Classifier
print("[4] Loading Classifier...")
from core.classifier import IntentClassifier
classifier = IntentClassifier(model_dir="models")

# 5. Init Automation + Orchestrator
print("[5] Loading Orchestrator...")
from core.automation import AutomationEngine
from core.orchestrator import WorkflowOrchestrator
engine = AutomationEngine(config)
orchestrator = WorkflowOrchestrator(engine)

# 6. Test commands
print("\n" + "=" * 60)
print("  TEST RESULTS")
print("=" * 60)

test_cases = [
    ("start coding session",    "CODING_WORKFLOW"),
    ("start study session",     "STUDY_WORKFLOW"),
    ("begin studying",          "STUDY_WORKFLOW"),
    ("prepare assignment",      "ASSIGNMENT_WORKFLOW"),
    ("open youtube",            "OPEN_YOUTUBE"),
    ("take screenshot",         "TAKE_SCREENSHOT"),
    ("open chrome",             "OPEN_CHROME"),
    ("open terminal",           "OPEN_TERMINAL"),
    ("open downloads",          "OPEN_DOWNLOADS"),
    ("take a break",            "BREAK_WORKFLOW"),
    ("search google",           "SEARCH_GOOGLE"),
    ("open chatgpt",            "OPEN_CHATGPT"),
]

passed = 0
failed = 0

for text, expected in test_cases:
    normalized, _ = nlp.process(text)
    intent, confidence = classifier.predict(normalized)
    
    status = "PASS" if intent == expected else "FAIL"
    if status == "PASS":
        passed += 1
    else:
        failed += 1
    
    print(f"  [{status}] '{text}' -> {intent} (conf={confidence:.2f}) expected={expected}")

print(f"\n  Results: {passed}/{len(test_cases)} passed, {failed} failed")
print(f"  Pipeline: {'ALL TESTS PASSED' if failed == 0 else 'SOME TESTS FAILED'}")
print()
