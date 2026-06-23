import numpy as np
import tensorflow as tf

from src.data import _prepare


def test_prepare_shapes_and_range():
    imgs = np.random.randint(0, 256, size=(20, 64, 64, 3)).astype("uint8")
    labels = np.random.randint(0, 10, size=(20,)).astype("int64")
    ds = tf.data.Dataset.from_tensor_slices({"image": imgs, "label": labels})
    out = _prepare(ds, img_size=96, batch=8, training=False)
    x, y = next(iter(out))
    assert tuple(x.shape[1:]) == (96, 96, 3)
    assert x.dtype == tf.float32
    assert 0.0 <= float(tf.reduce_min(x)) and float(tf.reduce_max(x)) <= 255.0
    assert int(y.shape[0]) == 8
    assert int(tf.reduce_max(y)) < 10
