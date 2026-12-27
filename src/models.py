"""Recover the original Keras container or train a new CNN."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from .config import LEGACY_ARCHIVE, LEGACY_MODEL, INPUT_SHAPE, NUM_CLASSES


def recover_legacy(archive=LEGACY_ARCHIVE, destination=LEGACY_MODEL):
    """The original .zip is itself a Keras archive, not an outer ZIP."""
    archive, destination = Path(archive), Path(destination)
    with zipfile.ZipFile(archive) as z:
        if not {"config.json", "metadata.json", "model.weights.h5"} <= set(z.namelist()):
            raise ValueError("Unexpected archive format.")
        config = json.loads(z.read("config.json"))
        layers = config["config"]["layers"]
        if tuple(layers[0]["config"]["batch_shape"][1:]) != INPUT_SHAPE:
            raise ValueError("Unexpected model input.")
        if layers[-1]["config"].get("units") != NUM_CLASSES:
            raise ValueError("Unexpected class count.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.read_bytes() != archive.read_bytes():
        shutil.copyfile(archive, destination)
    return destination


def load_classifier(path=None):
    import tensorflow as tf
    model = tf.keras.models.load_model(
        str(path or recover_legacy()), compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != INPUT_SHAPE or model.output_shape[-1] != NUM_CLASSES:
        raise ValueError("Model does not match the GTSRB input/output contract.")
    return model


def build_model():
    import tensorflow as tf
    from tensorflow.keras import layers
    model = tf.keras.Sequential([
        layers.Input(INPUT_SHAPE),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"),
        layers.Dropout(0.5), layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="traffic_sign_cnn")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    load_classifier(args.model).summary()
