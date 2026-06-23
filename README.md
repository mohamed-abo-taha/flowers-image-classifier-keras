# Flowers Image Classifier (TensorFlow / Keras)

A transfer-learning image classifier for the [TF Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers)
dataset (5 classes: daisy, dandelion, roses, sunflowers, tulips). It is a small,
end-to-end example of how I build a vision model for production: a clean input
pipeline, hyperparameter search, explainability, exported artifacts for serving,
and an inference API.

Built with TensorFlow 2 / Keras 3.

## Approach

- **Backbone:** MobileNetV2 pretrained on ImageNet, used frozen as a feature
  extractor. Features are extracted once and cached, so the head trains in
  seconds on CPU.
- **Head:** a small dense classifier on top of the 1280-d pooled features.
- **Hyperparameter search:** KerasTuner tunes the head (width, dropout, learning
  rate) against validation accuracy.
- **Explainability:** Grad-CAM overlays show which part of the image drove each
  prediction.
- **Export:** the backbone and trained head are composed into one
  `image -> probabilities` model, saved as a Keras model, a TensorFlow
  SavedModel, and a quantized TFLite file.
- **Serving:** a FastAPI endpoint takes an uploaded image and returns top-k
  classes.

## Results

Held-out test split (10% of the data, never seen in training or tuning):

| metric | value |
| --- | --- |
| accuracy | 89.9% |
| macro F1 | 0.899 |

Best head hyperparameters (KerasTuner): 512 units, dropout 0.3, learning rate 0.003

![confusion matrix](assets/confusion_matrix.png)

Grad-CAM on test images (top: input, bottom: class activation):

![grad-cam](assets/gradcam.png)

Training curve:

![training curve](assets/training_curve.png)

## Layout

```
src/
  data.py       # tf_flowers loading + tf.data pipeline (deterministic 80/10/10 split)
  model.py      # frozen MobileNetV2 backbone + trainable head + full-model assembly
  train.py      # extract features -> KerasTuner -> train -> export -> evaluate
  evaluate.py   # metrics + confusion-matrix / training-curve figures
  gradcam.py    # Grad-CAM overlays
  serve.py      # FastAPI inference service
tests/          # pipeline + model unit tests (no dataset download needed)
results/        # metrics.json
assets/         # figures used in this README
```

## Run it

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

# train (downloads tf_flowers on first run), with hyperparameter search
PYTHONPATH=. python -m src.train --tune --trials 8 --epochs 50

# evaluate a saved model on the test split
PYTHONPATH=. python -m src.evaluate

# serve
PYTHONPATH=. uvicorn src.serve:app --reload
# POST an image:
# curl -F file=@some_flower.jpg "http://127.0.0.1:8000/predict?top_k=3"

# tests
PYTHONPATH=. pytest -q
```

## Notes and limitations

- The backbone is frozen, which keeps training fast on CPU and is enough to get
  strong accuracy on this dataset. The code also supports fine-tuning the top
  backbone layers (lower learning rate, more epochs) for a few extra points,
  which is worth doing on a GPU.
- TF Flowers is a small, 5-class dataset; these numbers describe this dataset,
  not general image classification.
- TensorFlow has no native GPU support on Windows for versions >= 2.11, so this
  was trained on CPU. The feature-caching design is what keeps that practical.
