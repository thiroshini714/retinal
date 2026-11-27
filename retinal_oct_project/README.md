# Retinal Disease Detection Using Deep Learning on OCT Images

Four-class classification of retinal OCT B-scans (**CNV, DME, DRUSEN, NORMAL**) on the authentic
**OCT2017** dataset from Hugging Face ([`chehablab/OCT2017`](https://huggingface.co/datasets/chehablab/OCT2017)),
with a NumPy network from scratch, a custom PyTorch CNN, four transfer-learning architectures, Grad-CAM
explanations and a Streamlit application.

> **Educational prototype - not a clinical diagnostic tool.**

**Status:** the code is complete. **No experiment has been run yet**, so this repository contains
no results, trained weights or report numbers. They are produced by running the Colab notebook.
See [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) for what is implemented, tested, untested and pending.

---

## Quick start (Google Colab, recommended)

1. Upload `retinal_oct_project.zip` to the root of your Google Drive (`MyDrive/`).
2. Open `notebooks/OCT_Retinal_Disease_Colab.ipynb` in Colab (upload it, or open it from Drive after unzipping).
3. `Runtime -> Change runtime type -> T4 GPU` (any GPU works; A100/L4 is faster).
4. Run the cells top to bottom. Everything is stored under `MyDrive/retinal_oct_work`.

### Working across several Colab sessions
The full plan is 30 training runs (21 tuning runs on a subset + 9 final runs on all training data), so it
will need several sessions. That is expected:

* Every epoch writes `last.pt` (full training state) to Drive; a disconnect loses at most the epoch in progress.
* After reconnecting: run **Setup cells 1-4**, then the **Status** cell, then continue at the stage you were on.
  Finished runs are skipped automatically and partial runs resume from their last epoch.
* Hyperparameters are frozen in `runs/<id>/params.json` at first start, so a resumed run never changes settings.

Suggested session plan (adjust to your GPU time):

| Session | Notebook stages |
|---|---|
| 1 | Setup, Stage 1 audit (first scan + cache build), Stage 2 splits, tests, NumPy network |
| 2 | Custom CNN tuning: `cnn_grid`, `cnn_activation`, `cnn_loss`, `cnn_regularisation` |
| 3 | `cnn_final`, start `transfer` |
| 4+ | Finish `transfer`, evaluation, analysis, export, Streamlit, report/presentation |

---

## Pipeline and methodology

| Stage | Command | Output (in the work dir) |
|---|---|---|
| Acquisition, schema, integrity, statistics, figures | `python main.py audit` | `results/dataset/*.json`, `results/figures/dataset/`, `manifest/manifest.csv`, `cache/*.npy` |
| Leakage audit + splits + tuning subset | `python main.py splits` | `results/dataset/split_report.json`, `tuning_subset.json` |
| NumPy network from scratch | `python main.py numpy-nn` | `results/numpy_nn/` |
| Training (resumable) | `python main.py train --group <g>` / `--exp <id>` / `--pending` | `runs/<id>/` |
| Progress | `python main.py status` | table of done/pending runs |
| Test evaluation + efficiency (final models only) | `python main.py evaluate` | `results/evaluation/<id>/` |
| Tables, comparison, misclassification, Grad-CAM | `python main.py analyse` | `results/tuning/`, `results/comparison/`, Grad-CAM figures |
| Export best model | `python main.py export` | `export/` and `models/` |
| Report + presentation | `python main.py report` | `docs/report.docx`, `docs/presentation.pptx` |

**Dataset integrity.** The real schema is inspected and saved; label, original-split, patient and
image-ID columns are detected from known names or set explicitly in `configs/config.yaml`. The pipeline
stops instead of guessing if a column can't be found. Every image is decoded once and checked for readability.
Unreadable files are counted and excluded, never silently dropped. Exact duplicates are found by MD5 of both
the file bytes and the decoded pixels.

**Patient IDs** are taken from the patient field, or from the conventional `CLASS-patient-image` filename
pattern. Either way they are cross-checked against each other and against the labels. Patient-level separation is
claimed **only** if that verification passes and the final split has zero patient overlap.

**Splits.** The official test split is kept exactly as published and used only to evaluate final models.
Patients or identical images shared between the original train and test splits are measured. If any exist, the
pipeline stops until you choose `overlap_policy: exclude_from_train` (removes the affected *training* records,
counted and reported) or `report_only` (keeps them and flags test metrics as possibly optimistic). Validation is
10% of the original training split, grouped by patient (`StratifiedGroupKFold`).

**Preliminary tuning** uses a patient-grouped, class-stratified 20% subset of the training split, with the
sampling method, size and class balance saved. **Final models use all permitted training data.**

**Experiments** (`configs/experiments.yaml`):

* Custom CNN: batch size {32, 64, 128} x learning rate {1e-2, 1e-3, 1e-4}, then activation {ReLU, LeakyReLU, ELU},
  then loss {CE, weighted CE, label smoothing}, then regularisation ablation {none, BN, Dropout, L2, all,
  all + early stopping}. Each stage inherits the best validated settings of the previous one. Final custom CNN on full training data.
* Transfer learning on full training data: ResNet18, VGG16, MobileNetV2, DenseNet121 (ImageNet weights),
  each as a frozen feature extractor (only the new 4-way layer trains) and fully fine-tuned.
* Class imbalance: inverse-frequency class-weighted loss (no duplication or synthetic images).
* Selection: validation macro-F1. Early stopping: validation loss.

---

## Running locally (optional)

```bash
pip install -r requirements.txt
export RETINA_OCT_WORK_DIR=$PWD/work        # default path is the Colab Drive location
# set paths.local_cache_dir: "" in configs/config.yaml (or keep a fast local path)
python main.py audit && python main.py splits && python main.py train --pending
```

### Streamlit app
```bash
pip install -r requirements-app.txt
# put best_model.pt + model_card.json (from main.py export) into models/
streamlit run app/streamlit_app.py
```
The app validates uploads (type, size, readability, minimum resolution, colour warning). It shows the image,
the predicted category, its confidence, all class probabilities, a short explanation of the category,
an optional Grad-CAM overlay and the educational-prototype disclaimer. In Colab, use notebook Stage 17.

---

## Testing

| Folder | What it tests | Needs |
|---|---|---|
| `tests/unit` | Data logic (schema, patient IDs, leakage audit, splits, integrity, statistics), NumPy network incl. gradient checks, registry, metrics, upload validation, reporting guards | nothing extra |
| `tests/torch_code` | Models, freezing, transforms, DataLoader, checkpoint/resume, Grad-CAM, predictor - random weights | PyTorch |
| `tests/integration` | Checks on the real OCT2017 manifest, cache, splits and exported model | completed pipeline stages |

`python -m pytest tests -q`. Tests verify the code; they are **not** model experiments.
`docs/test_report_local.md` is the report from the build environment (no PyTorch or dataset there). Notebook Stage 16
writes the full `docs/test_report.md` in Colab.

---

## Project structure

```
configs/            config.yaml (paths, dataset columns, splits, preprocessing), experiments.yaml (all 30 runs)
src/retina_oct/
  data/             hf_loader, schema, manifest (integrity scan + cache), patient_ids, splits, statistics, visualize, stage
  preprocessing/    resize (shared by training and app), transforms, dataset
  numpy_nn/         activations, losses, optimizers, network (Perceptron, MLP), gradcheck, experiment
  models/           custom_cnn, transfer, factory
  training/         trainer (AMP, checkpoint/resume, early stopping), runner
  tuning/           registry (grid expansion, validation-based inheritance)
  evaluation/       metrics, plots, stage (test eval, efficiency, comparison, misclassification, Grad-CAM, export)
  explainability/   gradcam
  inference/        predictor (upload validation + prediction)
  reporting/        build (DOCX/PPTX from results), test_report
app/                streamlit_app.py
notebooks/          OCT_Retinal_Disease_Colab.ipynb   (generated by tools/build_notebook.py)
tests/              unit, torch_code, integration
docs/               PROJECT_STATUS.md, REQUIREMENTS_MAPPING.md, dataset README, test reports, (report.docx, presentation.pptx after running)
models/             exported model (after running)
main.py             command-line entry point
```

## Git
The repository is already initialised with an initial commit. To publish it:
`git remote add origin <url> && git push -u origin main`. `.gitignore` excludes data, caches and weights.

## Dataset and references
OCT2017 originates from Kermany et al., *Cell* 172(5), 2018. The Hugging Face copy used here is
`chehablab/OCT2017`. The resolved commit is recorded in `results/dataset/acquisition.json`.
