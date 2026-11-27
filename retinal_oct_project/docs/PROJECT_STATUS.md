# Project status

Build environment limits: this code was written in a sandbox **without PyTorch, without access to
Hugging Face and without a GPU**. So no dataset statistic, training result, metric, figure or screenshot
exists yet. All of them are produced by running `notebooks/OCT_Retinal_Disease_Colab.ipynb`.

Legend: **Tested** = executed here by automated tests. **Untested** = written and statically checked
(syntax, cross-module imports) but needs PyTorch / the dataset to execute. **Pending** = requires running the pipeline.

## Components

| Component | Files | State |
|---|---|---|
| Configuration, atomic JSON writes | `config.py`, `configs/*.yaml` | Implemented - tested |
| Schema inspection / column resolution / label + split normalisation | `data/schema.py` | Logic tested; HF schema read **untested** (needs HF) |
| Hugging Face acquisition + commit recording | `data/hf_loader.py` | Implemented - **untested** (HF blocked here) |
| Integrity scan (decode, format, size, MD5, pixel MD5) | `data/integrity.py` | Tested |
| Manifest + resized cache builder (single pass, multiprocess) | `data/manifest.py` | Implemented - **untested** (needs HF) |
| Patient-ID parsing and verification | `data/patient_ids.py` | Tested |
| Leakage audit, policy enforcement, patient-grouped split, tuning subset | `data/splits.py` | Tested |
| Dataset statistics, train pixel mean/std | `data/statistics.py` | Tested |
| Dataset figures | `data/visualize.py`, `data/stage.py` | Implemented - **untested** on real data |
| Shared resize (training = app) | `preprocessing/resize.py` | Tested |
| NumPy perceptron + MLP, ReLU/Sigmoid/Tanh, CE, backprop, SGD/Momentum/Adam, L2, gradient check | `numpy_nn/*` | Tested (gradient checks pass; experiment wiring tested on fixtures) |
| Transforms, cache Dataset, DataLoader, class weights | `preprocessing/transforms.py`, `dataset.py` | Implemented - tests written (`tests/torch_code`), **not run** here |
| Custom CNN | `models/custom_cnn.py` | Implemented - tests written, **not run** |
| Transfer models (4 x frozen/finetune), head replacement, BN freezing | `models/transfer.py` | Implemented - tests written, **not run** |
| Trainer: AMP, checkpoint/resume on Drive, early stopping, scheduler | `training/trainer.py` | Implemented - resume test written, **not run** |
| Experiment registry + validation-based inheritance | `tuning/registry.py` | Tested |
| Metrics (accuracy, P/R/F1 per class + macro/weighted, specificity, CM, AUC) | `evaluation/metrics.py` | Tested |
| Test evaluation (final models only), efficiency, comparison, misclassification, export | `evaluation/stage.py` | Implemented - final-only guard test written, **not run** |
| Grad-CAM | `explainability/gradcam.py` | Implemented - tests for all 5 model types written, **not run** |
| Upload validation | `inference/predictor.py` | Tested |
| Predictor (load card + weights, predict, Grad-CAM) | `inference/predictor.py` | Implemented - end-to-end test written, **not run** |
| Streamlit app | `app/streamlit_app.py` | Implemented - **untested** (no Streamlit/PyTorch here) |
| CLI | `main.py` | Implemented - **untested** end to end |
| Colab notebook (51 cells) | `notebooks/` | Generated, code cells syntax-checked - **not executed** |
| Report (DOCX) / presentation (PPTX) builders | `reporting/build.py` | Guard + partial build tested; final documents **pending** results |
| Test report generator | `reporting/test_report.py` | Tested (`docs/test_report_local.md`) |

## Test results in this environment
64 passed, 0 failed, 8 not performed (PyTorch module + 7 integration tests): see `docs/test_report_local.md`.
Bugs these tests found and fixed during development: ReLU gradient-check false alarm at the kink (test fixture),
pandas 3 dropping the grouping column in `groupby().apply` (would have crashed per-class sampling in Colab),
and a test-folder name (`tests/torch`) that shadowed the real `torch` package.

## Pending (requires running the notebook)
1. Dataset acquisition, real schema, statistics and figures; pin `dataset.revision`.
2. Patient-ID verification result and leakage audit, then your `overlap_policy` decision.
3. All 30 training runs and the NumPy experiments.
4. Test evaluation, comparison, efficiency, misclassification analysis, Grad-CAM.
5. Exported model, Streamlit screenshots.
6. `docs/report.docx` and `docs/presentation.pptx` (built from results), then the highlighted
   `[AUTHOR ANALYSIS REQUIRED]` paragraphs (I can write these once you share the results zip from Stage 19).
7. Full test report in Colab (`docs/test_report.md`).

## Needs confirmation from `OCT dataset.ipynb`
Loading call/revision, original-split column, validation ratio, input size, prescribed preprocessing
(all configurable in `configs/config.yaml`).

## Known limitations / deliberate choices
* Preliminary tuning on a 20% training subset (Colab compute). Final models use all permitted training data.
* "Frozen" = only the new output layer trains. For VGG16 this means its ImageNet FC layers stay frozen too.
* Resuming restores model/optimiser/scheduler/RNG state at epoch boundaries. Mid-epoch progress is not saved.
* Duplicate detection finds exact copies only, not near-duplicates.
