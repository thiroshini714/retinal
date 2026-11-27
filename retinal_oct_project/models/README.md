# models/

`main.py export` copies the best final model here (selected by validation macro-F1):

- `best_model.pt` - state dict (git-ignored because of size; share it via Drive or a GitHub release)
- `model_card.json` - architecture, class order, preprocessing, selection metric and test metrics

The Streamlit app loads this folder by default (override with `RETINA_OCT_MODEL_DIR`).
No model is included until the training pipeline has actually been run.
