# training/evaluate_pipeline.py
# Measures the whole command-understanding pipeline (rules + BERT + MiniLM + RF + keywords),
# not just one model, and picks BERT's confidence threshold on the VALIDATION split only.
#
#   python training/evaluate_pipeline.py            measure with the threshold in config.json
#   python training/evaluate_pipeline.py --tune     choose the threshold on val, save it, then measure
#
# Saves results/pipeline_evaluation.json and results/pipeline_predictions.csv.
# Note: the rules in core/command_rules.py were written after looking at errors on test.csv, so
# only data/fresh_eval.csv (phrases written before the rules) is free of that influence.

import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.classifier import IntentClassifier
from core.nlp import NLPProcessor

CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.json")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PREFERRED = 0.55   # used only to break ties between equally good thresholds


def load(name):
    path = "data/fresh_eval.csv" if name == "fresh" else f"data/splits/{name}.csv"
    return pd.read_csv(os.path.join(PROJECT_ROOT, path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    nlp = NLPProcessor()
    clf = IntentClassifier(model_dir=os.path.join(PROJECT_ROOT, "models"))
    if clf.bert_model is None:
        sys.exit("BERT did not load, so there is nothing to measure.")

    bert_raw, cache = clf._predict_bert, {}

    def cached_bert(text):
        if text not in cache:
            cache[text] = bert_raw(text)
        return cache[text]

    clf._predict_bert = cached_bert

    data = {}
    for name in ("val", "test", "fresh"):
        df = load(name)
        data[name] = (df, [nlp.process(t) for t in df["text"].astype(str)])

    def run(name, threshold):
        clf.bert_conf_threshold = threshold
        df, processed = data[name]
        with contextlib.redirect_stdout(io.StringIO()):
            out = [clf.predict(n, e, return_method=True) for n, e in processed]
        return df, out

    threshold = float(config.get("bert_confidence_threshold", 0.55))
    sweep = []
    if args.tune:
        for t in np.round(np.arange(0.30, 0.86, 0.05), 2):
            df, out = run("val", float(t))
            sweep.append({
                "threshold": float(t),
                "val_accuracy": float(accuracy_score(df["intent"], [o[0] for o in out])),
                "decided_by_bert": float(np.mean([o[2].startswith("BERT") for o in out])),
            })
            print("  threshold {threshold:.2f} | val accuracy {val_accuracy:.4f} | decided by BERT {decided_by_bert:.1%}".format(**sweep[-1]))
        best = max(s["val_accuracy"] for s in sweep)
        threshold = min((s["threshold"] for s in sweep if s["val_accuracy"] == best), key=lambda t: abs(t - PREFERRED))
        config["bert_confidence_threshold"] = threshold
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        print(f"  Chosen on validation: {threshold:.2f} (saved to config.json)")

    summary = {"threshold": threshold, "margin": clf.bert_margin_threshold, "validation_sweep": sweep}
    rows = []
    for name in ("val", "test", "fresh"):
        df, out = run(name, threshold)
        pred, conf, method = zip(*out)
        bert = [cached_bert(n) for n, _ in data[name][1]]
        summary[name] = {
            "commands": len(df),
            "pipeline_accuracy": float(accuracy_score(df["intent"], pred)),
            "pipeline_f1_macro": float(f1_score(df["intent"], pred, average="macro", zero_division=0)),
            "bert_alone_accuracy": float(np.mean([b[0] == y for b, y in zip(bert, df["intent"])])),
            "bert_mean_confidence": float(np.mean([b[1] for b in bert])),
            "bert_accepted": int(sum(b[1] >= threshold and b[2] >= clf.bert_margin_threshold for b in bert)),
            "decided_by": pd.Series(method).value_counts().to_dict(),
        }
        for t, y, p, c, m in zip(df["text"], df["intent"], pred, conf, method):
            rows.append({"set": name, "text": t, "expected": y, "predicted": p, "confidence": round(c, 3), "method": m, "correct": p == y})
        print(f"\n[{name}] " + json.dumps(summary[name], indent=2))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "pipeline_evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "pipeline_predictions.csv"), index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
