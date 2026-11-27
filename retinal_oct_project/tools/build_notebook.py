"""Generate notebooks/OCT_Retinal_Disease_Colab.ipynb (run: python tools/build_notebook.py)."""

import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Retinal Disease Detection Using Deep Learning on OCT Images - Colab pipeline

Runs the complete project on the **authentic OCT2017 dataset** (`chehablab/OCT2017`, Hugging Face):
acquisition -> audit -> leakage-safe splits -> NumPy network -> custom CNN tuning -> transfer learning (8 runs)
-> test evaluation -> comparison, misclassification, Grad-CAM -> export -> Streamlit -> report & presentation.

**Rules built into the code**
* No synthetic or substitute data. If the download fails, the error is shown unchanged.
* The official test set is never modified and is used **only** to evaluate final models.
* Model selection uses validation macro-F1 only.
* Every number in the report/presentation is read from files this notebook writes.

**Before you start:** `Runtime -> Change runtime type -> T4 GPU` (or better), then run the cells in order.

**Multiple sessions:** everything is saved on Google Drive. After a disconnect, run the *Setup* cells (1-4)
again and continue from the stage you were on - finished experiments are skipped, partial ones resume
from their last completed epoch. The *Status* cell shows what is left.
""")

md("## 1. Setup - GPU check")
code("""
!nvidia-smi
import torch
print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU. Runtime -> Change runtime type -> GPU. Training on CPU is impractically slow.")
""")

md("## 2. Setup - Google Drive and paths\nThe project folder and all outputs live on Drive so they survive disconnects.")
code("""
from google.colab import drive
drive.mount('/content/drive')

import os
PROJECT_DIR = '/content/drive/MyDrive/retinal_oct_project'   # project source code
WORK_DIR    = '/content/drive/MyDrive/retinal_oct_work'      # manifest, cache, checkpoints, results
os.environ['RETINA_OCT_WORK_DIR'] = WORK_DIR
os.makedirs(WORK_DIR, exist_ok=True)
""")

md("""
## 3. Setup - project code
**First session only:** upload `retinal_oct_project.zip` to `MyDrive/` and run this cell (it unzips once).
If you keep the project on GitHub instead, replace the unzip line with `!git clone <your-repo-url> {PROJECT_DIR}`.
""")
code("""
ZIP = '/content/drive/MyDrive/retinal_oct_project.zip'
if not os.path.exists(os.path.join(PROJECT_DIR, 'main.py')):
    !unzip -q -o "$ZIP" -d /content/drive/MyDrive/
%cd $PROJECT_DIR
!ls
""")

md("## 4. Setup - dependencies and imports\nPyTorch/torchvision are preinstalled on Colab; this adds the rest.")
code("""
!pip install -q "datasets>=2.19" "huggingface_hub>=0.23" "python-docx>=1.1" "python-pptx>=0.6.23" "streamlit>=1.36" pyyaml
import sys, json
sys.path.insert(0, os.path.join(PROJECT_DIR, 'src'))
from IPython.display import Image, display, Markdown
from retina_oct.config import load_config, load_json, work_dirs
cfg = load_config()
dirs = work_dirs(cfg)
print(json.dumps({k: cfg[k] for k in ('paths', 'dataset', 'splits')}, indent=2))

def show(path, width=900):
    path = str(path)
    if os.path.exists(path):
        display(Image(filename=path, width=width))
    else:
        print('not found:', path)
""")

md("""
## 5. Stage 1 - Dataset acquisition, schema, integrity, statistics, figures
Loads every Hub split, records the resolved commit hash, inspects the real schema, decodes **every**
image once (readability, format, size, mode, MD5), builds the resized grayscale cache and the manifest,
verifies patient IDs, and draws the dataset figures. Takes a while on the first run; it is reused afterwards.

If this cell raises a `SchemaError`, read the message: it lists the real columns. Set the column name in
`configs/config.yaml` (dataset section) and re-run - the code never guesses silently.
""")
code("""
from retina_oct.data.stage import run_audit
audit = run_audit(cfg)          # pass rebuild=True to rescan from scratch
print(json.dumps(audit['acquisition'], indent=2, default=str)[:3000])
""")
code("""
schema = load_json(dirs.results / 'dataset' / 'schema.json')
print('Columns:', schema['columns'])
print('Resolved columns:', json.dumps(schema['resolved_columns'], indent=2))
print('Features:', json.dumps(schema['features'], indent=2))
print('Value counts:', json.dumps(schema['value_counts'], indent=2))
print('Sample metadata:', json.dumps(schema['sample_metadata'], indent=2, default=str))
print('Consistency checks:', json.dumps(load_json(dirs.results / 'dataset' / 'consistency_checks.json'), indent=2))
""")
code("""
stats = audit['statistics']
print(json.dumps({k: stats[k] for k in ('total_records', 'readable_images', 'unreadable_images', 'class_counts',
      'class_percent', 'original_split_counts', 'class_by_original_split', 'format_counts', 'mode_counts',
      'distinct_dimensions', 'dimension_counts_top20', 'duplicates_by_file_bytes', 'duplicates_by_decoded_pixels')},
      indent=2))
print('\\nPATIENT ID VERIFICATION:')
print(json.dumps(audit['patient_ids'], indent=2))
""")
code("""
for name in ['samples_CNV', 'samples_DME', 'samples_DRUSEN', 'samples_NORMAL', 'class_distribution_counts',
             'class_distribution_percent', 'original_split_distribution', 'image_dimensions', 'preprocessing_preview']:
    show(dirs.figures / 'dataset' / f'{name}.png')
""")

md("""
### Items to confirm against `OCT dataset.ipynb` (if your course provides it)
* dataset loading call / repository revision -> `dataset.repo_id`, `dataset.revision`
* which column holds the original train/test designation -> `dataset.original_split_column`
* required validation ratio -> `splits.val_fraction`; required input size -> `preprocessing.image_size`
* any prescribed preprocessing -> `preprocessing.*`

After the first successful run, pin `dataset.revision` to the `resolved_commit_sha` printed above.
""")

md("""
## 6. Stage 2 - Leakage audit and train / validation / test split
The audit measures patients and identical images shared by the original train and test splits.
If any are found, the cell **stops** and asks you to choose a policy (the official test set is never changed):

* `exclude_from_train` - drop those patients'/images' **training** records (recommended; counted and reported)
* `report_only` - keep them; test metrics must then be reported as possibly optimistic

Validation (10%) is carved from the original training split, grouped by patient. The tuning subset is a
patient-grouped, class-stratified fraction of the training split.
""")
code("""
from retina_oct.data.splits import LeakageDecisionRequired, PatientIdsUnverified
from retina_oct.data.stage import run_splits
try:
    split_result = run_splits(cfg)
except (LeakageDecisionRequired, PatientIdsUnverified) as exc:
    print('DECISION REQUIRED:\\n', exc)
    print('\\nSet the policy in the next cell and re-run this cell.')
""")
code("""
# Only run this if the previous cell asked for a decision. Choose ONE and re-run the cell above.
import yaml
CHOICE = 'exclude_from_train'   # or 'report_only'
path = os.path.join(PROJECT_DIR, 'configs', 'config.yaml')
text = open(path).read().replace('overlap_policy: undecided', f'overlap_policy: {CHOICE}')
open(path, 'w').write(text)
cfg = load_config(); print('overlap_policy =', cfg['splits']['overlap_policy'])
""")
code("""
split_report = load_json(dirs.results / 'dataset' / 'split_report.json')
print(json.dumps(split_report, indent=2, default=str))
print(json.dumps(load_json(dirs.results / 'dataset' / 'tuning_subset.json'), indent=2))
show(dirs.figures / 'dataset' / 'final_split_distribution.png')
show(dirs.figures / 'dataset' / 'tuning_subset_distribution.png')
""")

md("## 7. Automated tests (unit + PyTorch code paths)\nThese verify the code with small fixtures; they are not experiments.")
code("""
!python -m pytest tests/unit tests/torch_code -q -rs --junitxml={WORK_DIR}/results/tests/junit_code.xml
""")

md("## 8. Stage 3 - NumPy neural network from scratch (no PyTorch)")
code("""
import numpy as np
from retina_oct.data.manifest import ensure_local_cache
from retina_oct.data.stage import load_split_manifest
from retina_oct.numpy_nn.experiment import run_numpy_experiments
np_results = run_numpy_experiments(cfg, load_split_manifest(cfg), np.load(ensure_local_cache(cfg), mmap_mode='r'))
print('Gradient check:', np_results['gradient_check'])
for group in ('activation_comparison', 'optimizer_comparison', 'l2_comparison'):
    print(group, {k: round(v['val_acc'][-1], 4) for k, v in np_results[group].items()})
for f in ('activations', 'optimizers', 'l2', 'perceptron'):
    show(dirs.figures / 'numpy_nn' / f'{f}.png')
""")

md("## 9. Status - which experiments are done\nRe-run this any time, especially after reconnecting.")
code("""
from retina_oct.training.runner import status_table, run_group, run_experiments, pending_ids
status_table(cfg)
""")

md("""
## 10. Stage 4 - Custom CNN tuning (tuning subset)
Each stage inherits the best **validation** settings of the previous one, so run them in order.
Every cell can be interrupted and re-run: finished runs are skipped, partial runs resume.
""")
code("run_group(cfg, 'cnn_grid')            # batch size x learning rate (9 runs)")
code("run_group(cfg, 'cnn_activation')      # ReLU / LeakyReLU / ELU")
code("run_group(cfg, 'cnn_loss')            # CE / weighted CE / label smoothing")
code("run_group(cfg, 'cnn_regularisation')  # none / BN / Dropout / L2 / all / all + early stopping")

md("## 11. Stage 5 - Final custom CNN (all permitted training data)")
code("run_group(cfg, 'cnn_final')")

md("""
## 12. Stage 6 - Transfer learning (all permitted training data)
Eight runs: ResNet18, VGG16, MobileNetV2, DenseNet121 x {frozen feature extractor, full fine-tuning}.
Run all pending ones, or a single run per session if time is short, e.g.
`run_experiments(cfg, ['transfer__vgg16_finetune'])`.
""")
code("""
print(pending_ids(cfg, 'transfer'))
run_group(cfg, 'transfer')
""")

md("## 13. Stage 7 - Evaluation of final models on the official test set + efficiency")
code("""
from retina_oct.evaluation import stage as ev
t = status_table(cfg)
finals = t.loc[t['final'] & (t['state'] == 'completed'), 'id'].tolist()
print('Completed final models:', finals)
for exp_id in finals:
    m = ev.evaluate_on_test(cfg, exp_id)
    e = ev.measure_efficiency(cfg, exp_id)
    print(f"{exp_id}: test acc {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | "
          f"GPU {e.get('gpu', {}).get('single_image_ms', float('nan')):.1f} ms/img | CPU {e['cpu']['single_image_ms']:.1f} ms/img")
""")

md("## 14. Stage 8 - Tuning tables, model comparison, misclassification analysis, Grad-CAM")
code("""
tables = ev.tuning_tables(cfg)
for g, tbl in tables.items():
    display(Markdown(f'### {g}')); display(tbl)
comparison = ev.final_comparison(cfg)
display(comparison)
best = ev.select_best(cfg); print('Best by validation macro-F1:', best)
""")
code("""
for f in ('cnn_grid_heatmap', 'cnn_activation_bars', 'cnn_loss_bars', 'cnn_regularisation_bars', 'cnn_regularisation_val_loss'):
    show(dirs.figures / 'tuning' / f'{f}.png')
for f in ('val_macro_f1', 'test_accuracy', 'test_macro_f1', 'transfer_val_f1'):
    show(dirs.figures / 'comparison' / f'{f}.png')
""")
code("""
for exp_id in comparison['id']:
    print(exp_id, ev.misclassification_analysis(cfg, exp_id)['by_pair'])
b = best['id']
ev.gradcam_figures(cfg, b)
ev.gradcam_model_comparison(cfg, comparison['id'].tolist())
out = dirs.results / 'evaluation' / b
for p in ('training_curves', 'confusion_matrix', 'per_class', 'misclassified_gallery'):
    show(out / f'{p}.png')
show(out / 'gradcam' / 'gradcam_correct.png'); show(out / 'gradcam' / 'gradcam_misclassified.png')
show(dirs.figures / 'comparison' / 'gradcam_model_comparison.png', 1100)
print(open(out / 'classification_report.txt').read())
""")

md("## 15. Stage 9 - Export the best model")
code("""
card = ev.export_best(cfg)
print(json.dumps(card, indent=2, default=str))
""")

md("## 16. Integration tests on the real outputs + full test report")
code("""
!python -m pytest tests -q -rs --junitxml={WORK_DIR}/results/tests/junit.xml
from retina_oct.reporting.test_report import build_test_report
build_test_report(f'{WORK_DIR}/results/tests/junit.xml', 'docs/test_report.md',
                  f'Colab, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}')
print(open('docs/test_report.md').read()[:3000])
""")

md("""
## 17. Streamlit application
Starts the app in the background and opens it through Colab's own port proxy (no third-party tunnel).
Try several real OCT images (e.g. from the test split) plus an invalid file to check error handling.
""")
code("""
!pip install -q "streamlit>=1.36"
os.environ['RETINA_OCT_MODEL_DIR'] = os.path.join(PROJECT_DIR, 'models')
get_ipython().system_raw(f'cd {PROJECT_DIR} && streamlit run app/streamlit_app.py --server.port 8501 --server.headless true > /content/streamlit.log 2>&1 &')
import time; time.sleep(8)
from google.colab.output import eval_js
print('Open the app:', eval_js("google.colab.kernel.proxyPort(8501)"))
""")
code("""
# Save a few REAL test images to Drive for testing uploads in the app
from PIL import Image as PILImage
frame = load_split_manifest(cfg)
cache = np.load(ensure_local_cache(cfg), mmap_mode='r')
os.makedirs(f'{WORK_DIR}/app_test_images', exist_ok=True)
for _, r in frame[frame['split'] == 'test'].groupby('label').head(2).iterrows():
    PILImage.fromarray(np.array(cache[int(r['row'])])).save(f"{WORK_DIR}/app_test_images/{r['label']}_{int(r['row'])}.png")
print(os.listdir(f'{WORK_DIR}/app_test_images'))
""")

md("""
## 18. Academic report (DOCX) and presentation (PPTX)
Built only from the result files. If anything is still pending the builder stops and lists it
(`allow_partial=True` builds a draft with every gap labelled `[PENDING]`). Paragraphs that need human
interpretation are highlighted as `[AUTHOR ANALYSIS REQUIRED]`.
""")
code("""
from retina_oct.reporting.build import build_all
for p in build_all(cfg, allow_partial=False):
    print('wrote', p)
""")

md("## 19. Package results (send this zip back for review/debugging)")
code("""
import shutil, datetime
stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M')
bundle = f'/content/oct_results_{stamp}'
os.makedirs(bundle, exist_ok=True)
shutil.copytree(dirs.results, f'{bundle}/results', dirs_exist_ok=True)
for f in ('docs/report.docx', 'docs/presentation.pptx', 'docs/test_report.md', 'models/model_card.json'):
    if os.path.exists(f): shutil.copy2(f, bundle)
for run in os.listdir(dirs.runs):   # small text files only, no checkpoints
    for f in ('summary.json', 'history.json', 'params.json'):
        src = dirs.runs / run / f
        if src.exists():
            os.makedirs(f'{bundle}/runs/{run}', exist_ok=True); shutil.copy2(src, f'{bundle}/runs/{run}/{f}')
print(shutil.make_archive(f'/content/drive/MyDrive/oct_results_{stamp}', 'zip', bundle))
""")

nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "OCT_Retinal_Disease_Colab.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, len(CELLS), "cells")
