"""TF Flowers loading and tf.data input pipelines.

``tf_flowers`` ships a single ``train`` split of 3,670 photos across 5 classes
(daisy, dandelion, roses, sunflowers, tulips). It is served from Google's CDN,
so it downloads reliably. We carve a deterministic 80/10/10 train/val/test
split from it.
"""
from __future__ import annotations

import tensorflow as tf
import tensorflow_datasets as tfds

IMG_SIZE = 160
AUTOTUNE = tf.data.AUTOTUNE

SPLITS = {
    "train": "train[:80%]",
    "val": "train[80%:90%]",
    "test": "train[90%:]",
}


def _prepare(ds, img_size, batch, training, max_examples=None):
    if max_examples is not None:
        ds = ds.take(max_examples)

    def _map(example):
        img = tf.cast(example["image"], tf.float32)
        img = tf.image.resize(img, (img_size, img_size))
        return img, example["label"]

    ds = ds.map(_map, num_parallel_calls=AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(2048, seed=0)
    return ds.batch(batch).prefetch(AUTOTUNE)


def load_splits(img_size=IMG_SIZE, batch=64, data_dir="data/tfds", max_examples=None):
    """Return (train_ds, val_ds, test_ds, class_names).

    Datasets yield (image, label): image is float32 in [0, 255], shape
    (img_size, img_size, 3); label is an int in [0, 5).
    """
    (train_raw, val_raw, test_raw), info = tfds.load(
        "tf_flowers",
        split=[SPLITS["train"], SPLITS["val"], SPLITS["test"]],
        with_info=True,
        as_supervised=False,
        shuffle_files=False,
        data_dir=data_dir,
    )
    class_names = list(info.features["label"].names)
    train_ds = _prepare(train_raw, img_size, batch, training=True, max_examples=max_examples)
    val_ds = _prepare(val_raw, img_size, batch, training=False)
    test_ds = _prepare(test_raw, img_size, batch, training=False)
    return train_ds, val_ds, test_ds, class_names
