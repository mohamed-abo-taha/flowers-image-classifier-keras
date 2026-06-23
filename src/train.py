"""Train the flowers image classifier end to end.

Pipeline: extract frozen-backbone features -> (optional KerasTuner search over
the head) -> train head -> compose a single image->probabilities model ->
export SavedModel + TFLite -> evaluate on the held-out test split -> write
metrics and figures.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
import keras
import keras_tuner as kt

from .data import IMG_SIZE, load_splits
from .evaluate import compute_metrics, plot_confusion, plot_history
from .gradcam import save_gradcam_grid
from .model import (
    assemble_full_model,
    build_featurizer,
    build_head,
    build_head_hp,
    make_base,
)

ART, RES, ASSETS = "artifacts", "results", "assets"


def extract(featurizer, ds, name):
    xs, ys, t0 = [], [], time.time()
    for imgs, labels in ds:
        xs.append(featurizer(imgs, training=False).numpy())
        ys.append(labels.numpy())
    X, y = np.concatenate(xs), np.concatenate(ys)
    print(f"  [{name}] features {X.shape} in {time.time() - t0:.1f}s", flush=True)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--tune-epochs", type=int, default=15)
    ap.add_argument("--max-train", type=int, default=None, help="cap train examples (debug)")
    ap.add_argument("--data-dir", default="data/tfds")
    args = ap.parse_args()

    for d in (ART, RES, ASSETS):
        os.makedirs(d, exist_ok=True)

    print("Loading TF Flowers ...", flush=True)
    train_ds, val_ds, test_ds, class_names = load_splits(
        IMG_SIZE, args.batch, data_dir=args.data_dir, max_examples=args.max_train
    )
    n_classes = len(class_names)
    print(f"classes ({n_classes}): {class_names}", flush=True)

    base = make_base(IMG_SIZE)
    featurizer = build_featurizer(base, IMG_SIZE)

    print("Extracting backbone features ...", flush=True)
    Xtr, ytr = extract(featurizer, train_ds, "train")
    Xval, yval = extract(featurizer, val_ds, "val")
    Xte, yte = extract(featurizer, test_ds, "test")

    if args.tune:
        print("KerasTuner search over the head ...", flush=True)
        tuner = kt.RandomSearch(
            lambda hp: build_head_hp(hp, n_classes),
            objective="val_accuracy",
            max_trials=args.trials,
            overwrite=True,
            directory=os.path.join(ART, "kt"),
            project_name="flowers_head",
        )
        es = keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        )
        tuner.search(
            Xtr, ytr, validation_data=(Xval, yval),
            epochs=args.tune_epochs, batch_size=args.batch, callbacks=[es], verbose=2,
        )
        best = tuner.get_best_hyperparameters(1)[0]
        best_hp = best.values
        print("best hp:", best_hp, flush=True)
        head = build_head(n_classes, units=best.get("units"),
                          dropout=best.get("dropout"), lr=best.get("lr"))
    else:
        best_hp = {"units": 256, "dropout": 0.3, "lr": 1e-3}
        head = build_head(n_classes, **best_hp)

    print("Training head ...", flush=True)
    es = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True)
    rlr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5)
    hist = head.fit(
        Xtr, ytr, validation_data=(Xval, yval),
        epochs=args.epochs, batch_size=args.batch, callbacks=[es, rlr], verbose=2,
    )

    full = assemble_full_model(base, head, IMG_SIZE)
    full.save(os.path.join(ART, "model.keras"))
    sm_dir = os.path.join(ART, "saved_model")
    try:
        full.export(sm_dir)
        conv = tf.lite.TFLiteConverter.from_saved_model(sm_dir)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        with open(os.path.join(ART, "model.tflite"), "wb") as f:
            f.write(conv.convert())
        print("SavedModel + TFLite written", flush=True)
    except Exception as e:  # noqa: BLE001
        print("SavedModel/TFLite export skipped:", e, flush=True)

    proba = head.predict(Xte, batch_size=256, verbose=0)
    y_pred = proba.argmax(1)
    metrics = compute_metrics(yte, y_pred, class_names)
    metrics.update(best_hp=best_hp, n_train=int(len(ytr)),
                   n_val=int(len(yval)), n_test=int(len(yte)))
    with open(os.path.join(RES, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(ART, "class_names.json"), "w") as f:
        json.dump(class_names, f)

    plot_confusion(yte, y_pred, class_names, os.path.join(ASSETS, "confusion_matrix.png"))
    plot_history(hist.history, os.path.join(ASSETS, "training_curve.png"))

    for imgs, labels in test_ds.take(1):
        save_gradcam_grid(base, head, imgs[:8].numpy(), class_names,
                          os.path.join(ASSETS, "gradcam.png"), true_labels=labels[:8].numpy())
        break

    print(f"\nTEST  accuracy={metrics['accuracy']:.4f}  macro_f1={metrics['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
