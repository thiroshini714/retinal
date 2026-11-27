# Dataset: OCT2017

* **Source used by this project:** Hugging Face `chehablab/OCT2017` - https://huggingface.co/datasets/chehablab/OCT2017
* **Origin:** Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep
  Learning", *Cell* 172(5), 2018.
* **Classes:** CNV (choroidal neovascularization), DME (diabetic macular edema), DRUSEN, NORMAL.

The dataset is **not** stored in this repository. `python main.py audit` (notebook Stage 1) downloads it
through the `datasets` library and records:

| File (in `<work_dir>/results/dataset/`) | Content |
|---|---|
| `acquisition.json` | requested and resolved commit, Hub splits and sizes, features, library version, timestamp |
| `schema.json` | real columns, features, ClassLabel names, value counts, sample metadata, resolved columns |
| `consistency_checks.json` | label vs diagnosis agreement, where the original split came from, Hub split vs original split |
| `patient_id_verification.json` | patient-ID source, coverage, agreement checks, verdict, issues |
| `dataset_statistics.json` | counts and percentages per class and split, formats, modes, dimensions, unreadable files, duplicates |
| `split_report.json` | leakage audit, chosen policy, exclusions, final split by class, post-split overlap checks, train pixel stats |
| `tuning_subset.json` | sampling method, seed, size, class balance vs full training split |

No statistics are written here by hand. Fill this section from those files after Stage 1 if you need a
static copy for submission.
