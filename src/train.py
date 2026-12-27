"""Train a fresh CNN; keep the original model untouched."""
import argparse
from pathlib import Path
from .config import TRAINED_MODEL, RESULTS_DIR, SEED, NUM_CLASSES
from .data_loader import locate_dataset, read_manifest, split_training, make_dataset
from .models import build_model


def main():
    import tensorflow as tf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    tf.keras.utils.set_random_seed(SEED)
    root = locate_dataset(args.data)
    table = read_manifest(root, "Train.csv")
    if set(table.ClassId) != set(range(NUM_CLASSES)):
        raise ValueError("Training dataset must include all 43 classes.")
    train, val = split_training(table)
    print(f"Training: {len(train)}; validation: {len(val)}")
    RESULTS_DIR.mkdir(exist_ok=True)
    TRAINED_MODEL.parent.mkdir(exist_ok=True)
    model = build_model()
    model.fit(make_dataset(train, shuffle=True), validation_data=make_dataset(val),
              epochs=args.epochs, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(TRAINED_MODEL), save_best_only=True,
                                           monitor="val_loss"),
        tf.keras.callbacks.CSVLogger(str(RESULTS_DIR / "training_history.csv")),
    ])
    print(f"Best checkpoint: {TRAINED_MODEL}")


if __name__ == "__main__":
    main()
