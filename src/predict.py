"""Image classification, not full-scene object detection."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .config import DEFAULT_THRESHOLD, NUM_CLASSES
from .labels import CLASS_NAMES
from .preprocessing import preprocess
from .models import load_classifier


def classify(model, image, threshold=DEFAULT_THRESHOLD):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be within [0, 1].")
    scores = np.asarray(model.predict(preprocess(image)[None, ...], verbose=0))[0]
    if (scores.shape != (NUM_CLASSES,) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1)
            or not np.isclose(scores.sum(), 1.0, atol=1e-3)):
        raise ValueError("Invalid model probabilities.")
    top = np.argsort(-scores, kind="stable")[:3]
    result = [{"class_id": int(i), "label": CLASS_NAMES[i], "score": float(scores[i])}
              for i in top]
    return {"accepted": result[0]["score"] >= threshold, "top3": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        print(json.dumps(classify(load_classifier(args.model), image, args.threshold), indent=2))


if __name__ == "__main__":
    main()
