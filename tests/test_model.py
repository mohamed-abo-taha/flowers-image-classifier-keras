import numpy as np

from src.model import (
    FEATURE_DIM,
    IMG_SIZE,
    assemble_full_model,
    build_featurizer,
    build_head,
    make_base,
)


def test_head_output_shape():
    head = build_head(10)
    out = head.predict(np.zeros((4, FEATURE_DIM), dtype="float32"), verbose=0)
    assert out.shape == (4, 10)
    assert np.allclose(out.sum(1), 1.0, atol=1e-4)


def test_featurizer_dim():
    base = make_base(IMG_SIZE)
    feat = build_featurizer(base, IMG_SIZE)
    x = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype="float32")
    assert feat.predict(x, verbose=0).shape == (1, FEATURE_DIM)


def test_full_model_forward():
    base = make_base(IMG_SIZE)
    head = build_head(10)
    full = assemble_full_model(base, head, IMG_SIZE)
    x = np.random.randint(0, 256, size=(2, IMG_SIZE, IMG_SIZE, 3)).astype("float32")
    out = full.predict(x, verbose=0)
    assert out.shape == (2, 10)
    assert np.allclose(out.sum(1), 1.0, atol=1e-4)
