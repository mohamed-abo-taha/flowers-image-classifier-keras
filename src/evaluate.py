"""Metrics and figures for the EuroSAT classifier."""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def compute_metrics(y_true, y_pred, class_names):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        ),
    }


def plot_confusion(y_true, y_pred, class_names, path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("EuroSAT — confusion matrix")
    thr = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, cm[i, j], ha="center", va="center", fontsize=6,
                color="white" if cm[i, j] > thr else "black",
            )
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history.get("accuracy", []), label="train")
    ax[0].plot(history.get("val_accuracy", []), label="val")
    ax[0].set_title("accuracy")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(history.get("loss", []), label="train")
    ax[1].plot(history.get("val_loss", []), label="val")
    ax[1].set_title("loss")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/model.keras")
    ap.add_argument("--data-dir", default="data/tfds")
    args = ap.parse_args()

    import keras

    from .data import IMG_SIZE, load_splits

    model = keras.models.load_model(args.model)
    _, _, test_ds, class_names = load_splits(IMG_SIZE, 64, data_dir=args.data_dir)
    ys, ps = [], []
    for imgs, labels in test_ds:
        ps.append(model.predict(imgs, verbose=0).argmax(1))
        ys.append(labels.numpy())
    m = compute_metrics(np.concatenate(ys), np.concatenate(ps), class_names)
    print(json.dumps({"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
