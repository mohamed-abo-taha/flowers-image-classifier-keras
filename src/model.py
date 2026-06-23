"""Model builders: a frozen MobileNetV2 backbone plus a trainable head.

Training is done on pre-extracted backbone features (fast on CPU), then the
backbone and the trained head are composed into one image-to-probabilities
model for export, Grad-CAM, and serving.
"""
from __future__ import annotations

import keras
from keras import layers

IMG_SIZE = 160
FEATURE_DIM = 1280  # MobileNetV2 (alpha=1.0) global-average-pooled output


def make_base(img_size=IMG_SIZE):
    base = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    base.trainable = False
    return base


def _rescale():
    # MobileNetV2 "tf" preprocessing: x/127.5 - 1, inputs arrive as 0-255 floats.
    return layers.Rescaling(1.0 / 127.5, offset=-1.0)


def build_featurizer(base, img_size=IMG_SIZE):
    inputs = keras.Input(shape=(img_size, img_size, 3))
    return keras.Model(inputs, base(_rescale()(inputs)), name="featurizer")


def build_head(n_classes, units=256, dropout=0.3, lr=1e-3):
    head = keras.Sequential(
        [
            keras.Input(shape=(FEATURE_DIM,)),
            layers.Dropout(dropout),
            layers.Dense(units, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(n_classes, activation="softmax"),
        ],
        name="head",
    )
    head.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return head


def build_head_hp(hp, n_classes):
    """KerasTuner builder over the classification head."""
    return build_head(
        n_classes,
        units=hp.Choice("units", [128, 256, 512]),
        dropout=hp.Float("dropout", 0.2, 0.5, step=0.1),
        lr=hp.Choice("lr", [1e-2, 3e-3, 1e-3, 3e-4]),
    )


def assemble_full_model(base, head, img_size=IMG_SIZE, name="flowers_classifier"):
    """Compose backbone + trained head into one 0-255 image -> probabilities model."""
    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    features = base(_rescale()(inputs))
    outputs = head(features)
    return keras.Model(inputs, outputs, name=name)
