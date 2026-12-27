"""Read GTSRB CSV manifests and keep the official test set separate."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from PIL import Image
from .config import DATASET, DATA_DIR, INPUT_SHAPE, NUM_CLASSES, SEED, BATCH_SIZE
from .preprocessing import preprocess


def locate_dataset(path=None):
    if path is None:
        if (DATA_DIR / "Train.csv").is_file():
            path = DATA_DIR
        else:
            import kagglehub
            path = kagglehub.dataset_download(DATASET)
    root = Path(path).resolve()
    candidates = [root] + [p.parent for p in root.rglob("Train.csv")]
    for candidate in candidates:
        if all((candidate / name).is_file() for name in ("Train.csv", "Test.csv")):
            return candidate
    raise FileNotFoundError("Could not locate Train.csv and Test.csv.")


def read_manifest(root, name):
    table = pd.read_csv(root / name)
    if not {"Path", "ClassId"} <= set(table.columns):
        raise ValueError(f"{name}: expected Path and ClassId columns.")
    if table.empty or table["Path"].duplicated().any():
        raise ValueError(f"{name}: empty manifest or duplicate paths.")
    labels = pd.to_numeric(table["ClassId"], errors="raise")
    if not labels.isin(range(NUM_CLASSES)).all():
        raise ValueError("Invalid class ID.")
    root = root.resolve()
    paths = [(root / str(p)).resolve() for p in table["Path"]]
    if any(not p.is_relative_to(root) or not p.is_file() for p in paths):
        raise ValueError(f"{name}: invalid or missing image path.")
    table = table.copy()
    table["ClassId"] = labels.astype(int)
    table["file"] = paths
    return table


def split_training(table, fraction=0.15):
    """Use entire sign tracks for validation, not adjacent video frames."""
    rng = np.random.default_rng(SEED)
    train, val = [], []
    for label, group in table.groupby("ClassId"):
        tracks = {}
        for index, path in zip(group.index, group["file"]):
            # Standard repack filename: class_track_frame.png
            match = re.fullmatch(r"(\d+)_(\d+)_(\d+)", path.stem)
            if not match or int(match[1]) != label:
                raise ValueError("Unrecognized GTSRB track naming; use the documented dataset.")
            tracks.setdefault(match[2], []).append(index)
        keys = list(tracks)
        if len(keys) < 2:
            raise ValueError(f"Class {label} needs two or more tracks.")
        rng.shuffle(keys)
        n = max(1, min(len(keys)-1, round(len(keys)*fraction)))
        val.extend(i for k in keys[:n] for i in tracks[k])
        train.extend(i for k in keys[n:] for i in tracks[k])
    return table.loc[train].reset_index(drop=True), table.loc[val].reset_index(drop=True)


def make_dataset(table, shuffle=False, batch_size=BATCH_SIZE):
    import tensorflow as tf
    def generate():
        for path, label in zip(table["file"], table["ClassId"]):
            with Image.open(path) as image:
                yield preprocess(image), np.int32(label)
    ds = tf.data.Dataset.from_generator(generate, output_signature=(
        tf.TensorSpec(INPUT_SHAPE, tf.float32), tf.TensorSpec((), tf.int32)))
    ds = ds.apply(tf.data.experimental.assert_cardinality(len(table)))
    if shuffle:
        ds = ds.shuffle(min(len(table), 4096), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
