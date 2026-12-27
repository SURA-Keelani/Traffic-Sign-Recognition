import unittest
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from src.labels import CLASS_NAMES
from src.preprocessing import preprocess
from src.predict import classify
from src.simulation import describe
from src.models import recover_legacy
from src.config import LEGACY_ARCHIVE
from src.data_loader import split_training
import pandas as pd


class FakeModel:
    def __init__(self, index, score):
        self.index, self.score = index, score

    def predict(self, x, verbose=0):
        assert x.shape == (1, 43, 43, 3)
        scores = np.full((1, 43), (1-self.score)/42)
        scores[0, self.index] = self.score
        return scores


class CoreTests(unittest.TestCase):
    def test_label_order(self):
        self.assertEqual(len(CLASS_NAMES), 43)
        self.assertEqual(CLASS_NAMES[14], "Stop")
        self.assertEqual(CLASS_NAMES[20], "Dangerous curve right")
        self.assertEqual(CLASS_NAMES[33:36], ("Turn right ahead", "Turn left ahead", "Ahead only"))

    def test_preprocess(self):
        x = preprocess(Image.new("L", (70, 50), 255))
        self.assertEqual(x.shape, (43, 43, 3))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue((x == 1).all())

    def test_confident(self):
        result = classify(FakeModel(14, .95), Image.new("RGB", (50, 60)))
        self.assertTrue(result["accepted"])
        self.assertEqual(result["top3"][0]["class_id"], 14)
        self.assertEqual(describe(result), "Stop sign scenario")

    def test_uncertain(self):
        result = classify(FakeModel(14, .5), Image.new("RGB", (50, 60)))
        self.assertFalse(result["accepted"])
        self.assertIn("Uncertain", describe(result))

    def test_grouped_split(self):
        table = pd.DataFrame([
            {"ClassId": label, "file": Path(f"{label:05d}_{track:05d}_{frame:05d}.png")}
            for label in range(2) for track in range(4) for frame in range(3)
        ])
        train, val = split_training(table)
        groups = lambda t: {p.stem.rsplit("_", 1)[0] for p in t["file"]}
        self.assertFalse(groups(train) & groups(val))
        self.assertEqual(len(train) + len(val), len(table))
        self.assertEqual(set(train.ClassId), set(val.ClassId))

    @unittest.skipUnless(LEGACY_ARCHIVE.exists(), "original archive not locally present")
    def test_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            p = recover_legacy(destination=Path(folder)/"model.keras")
            self.assertEqual(p.read_bytes(), LEGACY_ARCHIVE.read_bytes())


if __name__ == "__main__":
    unittest.main()
