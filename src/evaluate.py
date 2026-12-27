"""Evaluate a specified model on the official GTSRB test manifest."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             log_loss, ConfusionMatrixDisplay)
from .config import RESULTS_DIR, NUM_CLASSES
from .data_loader import locate_dataset, read_manifest, make_dataset
from .labels import CLASS_NAMES
from .models import load_classifier, recover_legacy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    path = args.model or recover_legacy()
    model = load_classifier(path)
    test = read_manifest(locate_dataset(args.data), "Test.csv")
    probabilities = model.predict(make_dataset(test).map(lambda x, y: x), verbose=1)
    true = test.ClassId.to_numpy()
    pred = probabilities.argmax(axis=1)
    report = classification_report(true, pred, labels=list(range(NUM_CLASSES)),
                                   target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    metrics = {"model": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "test_samples": len(true), "accuracy": float(accuracy_score(true, pred)),
               "log_loss": float(log_loss(true, probabilities, labels=list(range(NUM_CLASSES)))),
               "macro_f1": report["macro avg"]["f1-score"],
               "weighted_f1": report["weighted avg"]["f1-score"]}
    out = RESULTS_DIR / path.stem
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report).transpose().to_csv(out / "classification_report.csv")
    cm = confusion_matrix(true, pred, labels=list(range(NUM_CLASSES)))
    pd.DataFrame(cm).to_csv(out / "confusion_matrix.csv", index=False)
    fig, ax = plt.subplots(figsize=(14, 12))
    ConfusionMatrixDisplay(cm).plot(ax=ax, include_values=False, cmap="Blues")
    ax.set_title("GTSRB test confusion matrix (class IDs)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
