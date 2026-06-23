"""Grad-CAM overlays for the EuroSAT classifier.

Works on the frozen MobileNetV2 backbone: gradients of the predicted class
score flow back to the last convolutional feature map (``out_relu``).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
import keras

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LAST_CONV = "out_relu"  # MobileNetV2 final activation map


def heatmap(base, head, image_0_255, last_conv=LAST_CONV):
    feat_model = keras.Model(base.input, base.get_layer(last_conv).output)
    x = (image_0_255[None].astype("float32") / 127.5) - 1.0
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        conv = feat_model(x, training=False)
        tape.watch(conv)
        pooled = tf.reduce_mean(conv, axis=(1, 2))
        preds = head(pooled, training=False)
        cls = int(tf.argmax(preds[0]))
        score = preds[:, cls]
    grads = tape.gradient(score, conv)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], image_0_255.shape[:2]).numpy()[..., 0]
    return cam, cls, float(preds[0, cls])


def save_gradcam_grid(base, head, images_0_255, class_names, path, true_labels=None):
    n = len(images_0_255)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5))
    for i, img in enumerate(images_0_255):
        cam, cls, p = heatmap(base, head, img)
        axes[0, i].imshow(img.astype("uint8"))
        axes[0, i].axis("off")
        title = f"pred: {class_names[cls]}\n{p:.2f}"
        if true_labels is not None:
            title = f"true: {class_names[int(true_labels[i])]}\n" + title
        axes[0, i].set_title(title, fontsize=7)
        axes[1, i].imshow(img.astype("uint8"))
        axes[1, i].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, i].axis("off")
    fig.suptitle("Grad-CAM  (top: input · bottom: class activation)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
