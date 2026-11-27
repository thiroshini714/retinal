"""Build the academic report (DOCX) and presentation (PPTX) from files the pipeline actually wrote.

Every number and figure is read from <work_dir>/results. Nothing is typed in by hand. If a result
is missing, the documents say it is pending instead of filling the gap. Paragraphs that need human
interpretation (e.g. what the Grad-CAM maps show) are inserted as clearly highlighted
"AUTHOR ANALYSIS REQUIRED" notes rather than generated claims.
"""

from __future__ import annotations

import datetime as dt
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import PROJECT_ROOT, load_json, work_dirs
from ..tuning import registry as reg

REFERENCES = [
    "Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying medical diagnoses and treatable diseases by "
    "image-based deep learning. Cell, 172(5), 1122-1131.",
    "Kermany, D., Zhang, K., & Goldbaum, M. (2018). Labeled Optical Coherence Tomography (OCT) and Chest X-Ray "
    "Images for Classification. Mendeley Data.",
    "chehablab/OCT2017 dataset, Hugging Face Hub. https://huggingface.co/datasets/chehablab/OCT2017",
    "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.",
    "Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. ICLR.",
    "Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and "
    "linear bottlenecks. CVPR.",
    "Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. CVPR.",
    "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical "
    "image database. CVPR.",
    "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual "
    "explanations from deep networks via gradient-based localization. ICCV.",
    "Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal "
    "covariate shift. ICML.",
    "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to "
    "prevent neural networks from overfitting. JMLR, 15, 1929-1958.",
    "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. ICLR.",
    "Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS.",
]


class ResultsMissing(RuntimeError):
    pass


# ----------------------------------------------------------------------------- gather
def gather(config: dict[str, Any]) -> dict[str, Any]:
    dirs = work_dirs(config)
    res = dirs.results

    def opt_json(rel: str):
        path = res / rel
        return load_json(path) if path.exists() else None

    def opt_csv(rel: str):
        path = res / rel
        return pd.read_csv(path) if path.exists() else None

    registry = reg.load_registry()
    status = {e["id"]: (reg.run_summary(dirs.runs, e["id"]) or {}).get("state", "pending") for e in reg.expand(registry)}
    finals = [e["id"] for e in reg.expand(registry) if e["final"]]
    data = {
        "acquisition": opt_json("dataset/acquisition.json"), "schema": opt_json("dataset/schema.json"),
        "stats": opt_json("dataset/dataset_statistics.json"), "patients": opt_json("dataset/patient_id_verification.json"),
        "splits": opt_json("dataset/split_report.json"), "subset": opt_json("dataset/tuning_subset.json"),
        "numpy": opt_json("numpy_nn/numpy_nn_results.json"),
        "tuning": {g: opt_csv(f"tuning/{g}.csv") for g in ("cnn_grid", "cnn_activation", "cnn_loss", "cnn_regularisation")},
        "comparison": opt_csv("comparison/final_model_comparison.csv"),
        "eval": {i: opt_json(f"evaluation/{i}/test_metrics.json") for i in finals},
        "efficiency": {i: opt_json(f"evaluation/{i}/efficiency.json") for i in finals},
        "miscls": {i: opt_json(f"evaluation/{i}/misclassification_summary.json") for i in finals},
        "status": status, "finals": finals, "figures": dirs.figures, "results": res,
        "tests": _junit_summary(res / "tests" / "junit.xml"),
        "model_card": load_json(dirs.root / "export" / "model_card.json") if (dirs.root / "export" / "model_card.json").exists() else None,
    }
    return data


def _junit_summary(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    cases = []
    for case in root.iter("testcase"):
        outcome = "passed"
        for tag in ("failure", "error", "skipped"):
            el = case.find(tag)
            if el is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                detail = (el.get("message") or "")[:160]
                break
        else:
            detail = ""
        cases.append({"name": f"{case.get('classname', '').split('.')[-1]}::{case.get('name')}",
                      "outcome": outcome, "detail": detail})
    counts = pd.Series([c["outcome"] for c in cases]).value_counts().to_dict() if cases else {}
    return {"cases": cases, "counts": counts}


def check_complete(data: dict[str, Any], allow_partial: bool) -> list[str]:
    missing = []
    for key in ("acquisition", "stats", "splits", "numpy"):
        if data[key] is None:
            missing.append(key)
    pending = [k for k, v in data["status"].items() if v != "completed"]
    not_evaluated = [i for i in data["finals"] if data["eval"][i] is None]
    if pending:
        missing.append(f"{len(pending)} experiments not completed")
    if not_evaluated:
        missing.append(f"{len(not_evaluated)} final models not evaluated on test")
    if data["comparison"] is None:
        missing.append("final comparison table")
    if missing and not allow_partial:
        raise ResultsMissing("Cannot build documents from complete results; missing: " + "; ".join(missing)
                             + ". Finish the pipeline or pass --allow-partial (pending items are then labelled).")
    return missing


# ----------------------------------------------------------------------------- docx helpers
def _fmt(v, digits=4):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


class Doc:
    def __init__(self):
        from docx import Document
        from docx.shared import Pt

        self.doc = Document()
        style = self.doc.styles["Normal"]
        style.font.name = "Calibri"
        style.font.size = Pt(11)
        self.fig_no = 0
        self.tab_no = 0

    def h(self, text, level=1):
        self.doc.add_heading(text, level=level)

    def p(self, text, bold=False, italic=False):
        para = self.doc.add_paragraph()
        run = para.add_run(text)
        run.bold, run.italic = bold, italic
        return para

    def bullets(self, items):
        for item in items:
            self.doc.add_paragraph(item, style="List Bullet")

    def author_note(self, text):
        from docx.enum.text import WD_COLOR_INDEX

        para = self.doc.add_paragraph()
        run = para.add_run(f"[AUTHOR ANALYSIS REQUIRED] {text}")
        run.italic = True
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW

    def pending(self, what):
        from docx.enum.text import WD_COLOR_INDEX

        run = self.doc.add_paragraph().add_run(f"[PENDING] {what} - not yet produced by the pipeline.")
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW

    def table(self, frame: pd.DataFrame, caption: str, digits=4):
        from docx.shared import Pt

        self.tab_no += 1
        self.p(f"Table {self.tab_no}. {caption}", bold=True)
        t = self.doc.add_table(rows=1, cols=len(frame.columns))
        t.style = "Light Grid Accent 1"
        for cell, col in zip(t.rows[0].cells, frame.columns):
            cell.text = str(col)
        for _, row in frame.iterrows():
            cells = t.add_row().cells
            for cell, v in zip(cells, row):
                cell.text = _fmt(v, digits)
        for row in t.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        run.font.size = Pt(8.5)

    def figure(self, path: Path, caption: str, width_in=6.0):
        from docx.shared import Inches

        if not Path(path).exists():
            self.pending(f"Figure '{Path(path).name}'")
            return
        self.fig_no += 1
        self.doc.add_picture(str(path), width=Inches(width_in))
        self.p(f"Figure {self.fig_no}. {caption}", italic=True)

    def save(self, path: Path):
        self.doc.save(path)
        return path


# ----------------------------------------------------------------------------- report
def build_report(config: dict[str, Any], data: dict[str, Any], missing: list[str], out: Path) -> Path:
    names = config["dataset"]["class_names"]
    figs = data["figures"]
    d = Doc()
    d.doc.add_heading("Retinal Disease Detection Using Deep Learning on OCT Images", 0)
    d.p(f"Academic project report - generated {dt.date.today().isoformat()} from pipeline outputs")
    if missing:
        d.pending("Incomplete results: " + "; ".join(missing))

    stats, splits, comp = data["stats"], data["splits"], data["comparison"]
    best = data["model_card"]

    d.h("Abstract")
    if stats and comp is not None and not comp.empty:
        top = comp.iloc[0]
        d.p(f"This project develops a deep learning system that classifies retinal optical coherence tomography (OCT) "
            f"B-scans into four categories (CNV, DME, DRUSEN, NORMAL) using the OCT2017 dataset obtained from the "
            f"Hugging Face Hub ({stats['total_records']:,} records). A NumPy neural network built from scratch, a custom "
            f"convolutional neural network and four ImageNet-pretrained architectures (ResNet18, VGG16, MobileNetV2, "
            f"DenseNet121; each as a frozen feature extractor and fully fine-tuned) were trained with a patient-aware "
            f"validation split. The model with the highest validation macro-F1 was {top['model']} "
            f"(validation macro-F1 {top['val_macro_f1']:.4f}); on the official test set it reached an accuracy of "
            f"{top['test_accuracy']:.4f} and a macro-F1 of {top['test_macro_f1']:.4f}. Grad-CAM was used to visualise the "
            f"image regions driving predictions, and a Streamlit application provides interactive predictions. The system "
            f"is an educational prototype and not a clinical diagnostic tool.")
    else:
        d.pending("Abstract figures (requires completed experiments)")

    d.h("1. Introduction")
    d.p("Optical coherence tomography produces cross-sectional images of the retina and is central to diagnosing and "
        "monitoring macular disease. Reviewing large volumes of scans manually is time-consuming, which motivates "
        "automated screening support. Kermany et al. (2018) showed that deep convolutional networks trained on labelled "
        "OCT images can classify common retinal conditions; this project reproduces such a workflow end to end with a "
        "transparent, leakage-aware methodology.")

    d.h("2. Problem Statement")
    d.p("Develop an intelligent retinal disease detection system using deep learning and OCT images to automatically "
        "identify and classify retinal abnormalities into four categories: choroidal neovascularization (CNV), diabetic "
        "macular edema (DME), drusen and normal retinal scans, and provide an interactive interface for predictions.")

    d.h("3. Objectives")
    d.bullets([
        "Acquire and analyse the authentic OCT2017 dataset (structure, labels, class distribution, image properties).",
        "Implement a neural network from scratch in NumPy to study activations, backpropagation and optimisation.",
        "Build and tune a custom CNN in PyTorch (batch size, learning rate, activation, loss, regularisation).",
        "Apply transfer learning with ResNet18, VGG16, MobileNetV2 and DenseNet121 (feature extraction and fine-tuning).",
        "Evaluate all final models on the unseen official test set with accuracy, precision, recall, F1 and confusion matrices.",
        "Explain predictions with Grad-CAM and analyse misclassifications.",
        "Deliver a Streamlit application that shows the predicted category and confidence score.",
    ])

    d.h("4. Literature Review")
    d.p("Kermany et al. (2018) introduced the labelled OCT dataset used here and demonstrated transfer learning for OCT "
        "classification. Residual networks (He et al., 2016), VGG (Simonyan & Zisserman, 2015), MobileNetV2 (Sandler et al., "
        "2018) and DenseNet (Huang et al., 2017) are widely used ImageNet-pretrained backbones (Deng et al., 2009). Batch "
        "normalisation (Ioffe & Szegedy, 2015), dropout (Srivastava et al., 2014) and Adam (Kingma & Ba, 2015) are standard "
        "training components, and Grad-CAM (Selvaraju et al., 2017) is a common post-hoc explanation method for CNNs.")

    d.h("5. Existing System")
    d.p("OCT scans are typically interpreted manually by ophthalmologists or trained graders. This is accurate but "
        "time-consuming, depends on specialist availability and scales poorly for large screening programmes or remote care.")

    d.h("6. Proposed System")
    d.p("A reproducible pipeline that acquires the dataset, audits it, trains and compares several CNN families, explains "
        "predictions with Grad-CAM and serves the best validated model through a Streamlit web interface as decision support.")

    d.h("7. System Requirements")
    gpu = None
    for i in data["finals"]:
        e = data["efficiency"].get(i)
        if e and e.get("gpu"):
            gpu = e["gpu"]["name"]
            break
    d.bullets([
        "Software: Python 3, PyTorch, torchvision, Hugging Face datasets, scikit-learn, NumPy, pandas, matplotlib, Streamlit.",
        f"Training hardware used: {gpu or 'recorded after training (see efficiency results)'} (Google Colab).",
        "Inference: runs on a standard CPU; measured CPU latency is reported in Section 15.",
    ])

    d.h("8. System Architecture")
    d.p("The code is organised into modules for data acquisition and auditing (src/retina_oct/data), preprocessing "
        "(preprocessing), the NumPy network (numpy_nn), models (models), training with checkpoint/resume (training), the "
        "experiment registry (tuning), evaluation (evaluation), Grad-CAM (explainability), inference (inference) and the "
        "Streamlit app (app/). Data flows: Hugging Face -> manifest + integrity scan + resized cache -> leakage audit and "
        "patient-grouped split -> training runs -> validation-based selection -> test evaluation -> export -> application.")

    d.h("9. Dataset Collection and Understanding")
    acq = data["acquisition"]
    if acq and stats:
        d.p(f"Source: {acq['repo_id']} at commit {acq['resolved_commit_sha']} (datasets {acq['datasets_version']}), "
            f"acquired {acq['acquired_at_utc'][:10]}. Hub splits: {acq['hub_splits']}. Total records: "
            f"{stats['total_records']:,}; unreadable images: {stats['unreadable_images']:,}; distinct image dimensions: "
            f"{stats['distinct_dimensions']}.")
        d.table(pd.DataFrame({"class": names, "images": [stats["class_counts"][c] for c in names],
                              "percent": [stats["class_percent"][c] for c in names]}), "Class distribution (all records)", 2)
        rows = [{"original split": s, **{c: v.get(c, 0) for c in names}} for s, v in stats["class_by_original_split"].items()]
        d.table(pd.DataFrame(rows), "Images per class in each original split")
        dup = stats["duplicates_by_file_bytes"]
        d.p(f"Exact duplicate files: {dup['duplicate_groups']} groups ({dup['redundant_copies']} redundant copies; "
            f"{dup['groups_spanning_original_splits']} groups span original splits; {dup['groups_with_conflicting_labels']} "
            f"with conflicting labels). {dup['note']}")
        for c in names:
            d.figure(figs / "dataset" / f"samples_{c}.png", f"Real {c} samples from OCT2017.", 5.5)
        d.figure(figs / "dataset" / "class_distribution_counts.png", "Class distribution (counts).", 4.5)
        d.figure(figs / "dataset" / "original_split_distribution.png", "Original split by class.", 5)
        d.figure(figs / "dataset" / "image_dimensions.png", "Original image dimensions and aspect ratios.")
    else:
        d.pending("Dataset statistics")
    pat = data["patients"]
    if pat:
        d.p(f"Patient identifiers: source = {pat['source']}, verified = {pat['verified']}, patients = "
            f"{pat.get('num_patients', '-')}. Issues: {'; '.join(pat['issues']) or 'none'}.")

    d.h("10. Data Splitting and Leakage Control")
    if splits:
        audit = splits["overlap_audit_before_policy"]
        d.p(f"The official test set ({splits['official_test_images']:,} images) was kept unchanged. Before splitting, "
            f"{_fmt(audit.get('shared_patients'))} patients appeared in both the original training and test splits "
            f"({_fmt(audit.get('train_images_of_shared_patients'))} training images), and "
            f"{audit['exact_duplicate_images_across_train_test']} identical images were found across them. Policy applied: "
            f"{splits['overlap_policy']}. Validation method: {splits['validation_method']} "
            f"(target fraction {splits['val_fraction_target']}). Exclusions: {splits['exclusions'] or 'none'}.")
        rows = [{"split": s, **{c: v.get(c, 0) for c in names}} for s, v in splits["split_by_class"].items()]
        d.table(pd.DataFrame(rows), "Final split by class")
        d.p(splits["post_split_checks"]["statement"], bold=True)
        d.figure(figs / "dataset" / "final_split_distribution.png", "Final train/validation/test distribution.", 5)
    else:
        d.pending("Split report")
    if data["subset"]:
        s = data["subset"]
        d.p(f"Preliminary tuning used a subset of the training split: {s['sampling_method']}; {s['subset_images']:,} of "
            f"{s['full_train_images']:,} training images (fraction {s['actual_fraction']:.3f}, seed {s['seed']}). All final "
            f"models were trained on all permitted training data.")
        d.table(pd.DataFrame({"class": names, "subset %": [s["subset_class_percent"].get(c) for c in names],
                              "full train %": [s["full_train_class_percent"].get(c) for c in names]}),
                "Class balance of the tuning subset vs the full training split", 2)

    d.h("11. Data Preprocessing")
    pre = config["preprocessing"]
    d.bullets([
        f"Every image was decoded and validated once; unreadable files were excluded and counted.",
        f"Images were converted to 8-bit grayscale and resized to {pre['image_size']}x{pre['image_size']} "
        f"({pre['resize_mode']} mode) into a cache; originals were not modified.",
        "Custom CNN inputs were normalised with the training-split pixel mean/std; pretrained models received the "
        "grayscale channel replicated to three channels and ImageNet normalisation.",
        f"Training-only augmentation: rotation +/-{pre['augmentation']['rotation_degrees']} deg, translation "
        f"{pre['augmentation']['translate']}, horizontal flip, brightness/contrast jitter. No vertical flips, no synthetic "
        "images, no duplication.",
        "Class imbalance was handled with inverse-frequency class-weighted cross-entropy.",
    ])
    d.figure(figs / "dataset" / "preprocessing_preview.png", "Original images and their cached model inputs.", 4.5)

    d.h("12. Model Methodology")
    d.p("NumPy network: a Rosenblatt perceptron (NORMAL vs disease) and a multi-layer perceptron with softmax output, "
        "explicit forward propagation, cross-entropy loss, backpropagation (verified by a numerical gradient check) and "
        "SGD/Momentum/Adam optimisers, trained on real OCT images downsampled to "
        f"{config['numpy_nn']['input_size']}x{config['numpy_nn']['input_size']}.")
    d.p("Custom CNN: four blocks of [3x3 convolution, optional batch normalisation, activation] x2 + 2x2 max pooling "
        "(32-64-128-256 channels), global average pooling, a fully connected hidden layer with dropout and a 4-way output. "
        "Tuning proceeded in stages on the tuning subset: batch size x learning rate, then activation (ReLU, LeakyReLU, ELU), "
        "then loss (cross-entropy, weighted cross-entropy, label smoothing), then a regularisation ablation (none, BatchNorm, "
        "Dropout, L2, all, all + early stopping); each stage inherited the best validated settings of the previous one.")
    d.p("Transfer learning: ResNet18, VGG16, MobileNetV2 and DenseNet121 with ImageNet weights and a new 4-way output "
        "layer. 'Frozen' trains only the new output layer (all pretrained weights and BatchNorm statistics fixed); "
        "'finetune' trains the whole network. Model selection used validation macro-F1; early stopping monitored validation loss.")

    d.h("13. Implementation")
    d.p("Training used PyTorch with mixed precision on GPU, ReduceLROnPlateau scheduling, and per-epoch checkpoints on "
        "Google Drive that allow any run to resume after a Colab disconnect. Every hyperparameter set is frozen in the run "
        "folder, so results are traceable to their exact configuration.")

    d.h("14. Experimental Results")
    num = data["numpy"]
    if num:
        gc = num["gradient_check"]
        d.p(f"NumPy gradient check: max relative error {gc['max_relative_error']:.2e} -> "
            f"{'passed' if gc['passed'] else 'FAILED'}.")
        rows = []
        for group in ("activation_comparison", "optimizer_comparison", "l2_comparison"):
            for name, h in num[group].items():
                rows.append({"experiment": group.replace("_comparison", ""), "setting": name,
                             "final train acc": h["train_acc"][-1], "final val acc": h["val_acc"][-1],
                             "final val macro-F1": h["val_macro_f1"][-1], "seconds": h["seconds"]})
        d.table(pd.DataFrame(rows), "NumPy MLP experiments (validation split)")
        p_h = num["perceptron_normal_vs_disease"]
        d.p(f"Perceptron (NORMAL vs disease): final validation accuracy {p_h['val_acc'][-1]:.4f}.")
        for f, cap in (("activations", "activation functions"), ("optimizers", "optimisers"), ("l2", "L2 regularisation")):
            d.figure(figs / "numpy_nn" / f"{f}.png", f"NumPy MLP: {cap}.")
        d.author_note("Interpret the activation and optimiser curves (convergence speed, stability, over/underfitting).")
    else:
        d.pending("NumPy experiments")

    for group, title in (("cnn_grid", "batch size x learning rate"), ("cnn_activation", "activation functions"),
                         ("cnn_loss", "loss functions"), ("cnn_regularisation", "regularisation ablation")):
        t = data["tuning"][group]
        if t is None:
            d.pending(f"Custom CNN tuning: {title}")
            continue
        cols = ["variant", "best_val_macro_f1", "best_val_acc", "final_train_acc", "final_val_acc",
                "train_val_acc_gap", "epochs_run", "best_epoch"]
        d.table(t[cols], f"Custom CNN - {title} (tuning subset, validation metrics)")
        fig = figs / "tuning" / ("cnn_grid_heatmap.png" if group == "cnn_grid" else f"{group}_bars.png")
        d.figure(fig, f"Custom CNN - {title}.", 5)
        if group == "cnn_regularisation":
            d.figure(figs / "tuning" / "cnn_regularisation_val_loss.png", "Validation loss per regularisation variant.", 5.5)
            d.author_note("Discuss overfitting/underfitting from the train-val gaps and curves, and the effect of each regulariser.")

    if comp is not None and not comp.empty:
        cols = ["model", "val_macro_f1", "test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1",
                "test_weighted_f1", "test_recall_gap"]
        d.table(comp[cols], "Final models (sorted by validation macro-F1; test metrics reported, not used for selection)")
        d.figure(figs / "comparison" / "test_macro_f1.png", "Test macro-F1 of all final models.", 5.5)
        d.figure(figs / "comparison" / "transfer_val_f1.png", "Validation macro-F1 curves of transfer models.", 5.5)
        d.author_note("Compare frozen vs fine-tuned models and custom CNN vs pretrained networks.")

    d.h("15. Performance Evaluation")
    if best:
        exp_id = best["experiment"]
        m = data["eval"].get(exp_id)
        d.p(f"Selected model: {exp_id} (validation macro-F1 {best['selection']['val_macro_f1']:.4f}).", bold=True)
        if m:
            rows = [{"class": c, **{k: m["per_class"][c][k] for k in ("precision", "recall", "f1", "specificity", "support")}}
                    for c in names]
            d.table(pd.DataFrame(rows), f"Per-class test performance - {exp_id}")
            ev = data["results"] / "evaluation" / exp_id
            d.figure(ev / "confusion_matrix.png", f"Test confusion matrix - {exp_id}.", 4.2)
            d.figure(ev / "training_curves.png", f"Training and validation curves - {exp_id}.")
            mc = data["miscls"].get(exp_id)
            if mc:
                d.p(f"Misclassified: {mc['misclassified']} of {mc['test_images']} test images. Most frequent confusions: "
                    + ", ".join(f"{k} ({v})" for k, v in list(mc["by_pair"].items())[:4]) + ".")
                d.figure(ev / "misclassified_gallery.png", "Most confident test errors.")
            d.figure(ev / "gradcam" / "gradcam_correct.png", "Grad-CAM on correctly classified test images.")
            d.figure(ev / "gradcam" / "gradcam_misclassified.png", "Grad-CAM on misclassified test images.")
            d.figure(figs / "comparison" / "gradcam_model_comparison.png", "Grad-CAM of all final models on the same images.")
            d.author_note("State whether highlighted regions correspond to retinal structures/lesions (fluid, drusen, "
                          "neovascular membranes) or to irrelevant patterns, based on inspection of the figures.")
    else:
        d.pending("Best-model evaluation")
    eff_rows = []
    for i in data["finals"]:
        e = data["efficiency"].get(i)
        if e:
            eff_rows.append({"model": i.split("__", 1)[1], "params": e["parameters"]["total"],
                             "checkpoint MB": e["checkpoint_mb"], "train min": (e["total_train_seconds"] or 0) / 60,
                             "GPU ms/img": e.get("gpu", {}).get("single_image_ms"),
                             "CPU ms/img": e["cpu"]["single_image_ms"], "peak train GPU MB": e["peak_train_gpu_mem_mb"]})
    if eff_rows:
        d.table(pd.DataFrame(eff_rows), "Model efficiency (measured)", 2)

    d.h("16. Testing")
    tests = data["tests"]
    if tests:
        d.p(f"Automated test results: {tests['counts']}.")
        d.table(pd.DataFrame(tests["cases"]).rename(columns={"name": "test case", "outcome": "actual result"}),
                "Automated tests (unit tests verify code; they are not model experiments)", 0)
    else:
        d.pending("Automated test results (run the notebook's test cell)")

    d.h("17. Advantages")
    d.bullets(["Fully reproducible from the public dataset with a pinned revision.",
               "Explicit leakage audit and patient-aware validation.",
               "Several architectures compared under one protocol with validation-only model selection.",
               "Explanations (Grad-CAM) and a simple web interface."])

    d.h("18. Limitations")
    lim = ["Results come from one public dataset; performance on other devices, populations or protocols is unknown.",
           "Only four categories are modelled; other retinal conditions are not recognised.",
           "Grad-CAM highlights influential regions but is not a lesion segmentation.",
           "Preliminary tuning used a subset of the training data because of Colab compute limits.",
           "The system is an educational prototype and has no clinical validation."]
    if splits and not splits["post_split_checks"]["patient_level_separation_verified"]:
        lim.insert(0, "Patient-level separation could NOT be verified for this split (see Section 10); test metrics "
                      "may be optimistic.")
    d.bullets(lim)

    d.h("19. Future Enhancements")
    d.bullets(["External validation on independent OCT datasets.", "Volume-level (multi-B-scan) classification.",
               "Uncertainty estimation and calibration.", "Additional retinal disease categories."])

    d.h("20. Conclusion")
    if comp is not None and not comp.empty:
        top = comp.iloc[0]
        d.p(f"The pipeline met the project requirements. Of the final models, {top['model']} achieved the highest "
            f"validation macro-F1 ({top['val_macro_f1']:.4f}) with test accuracy {top['test_accuracy']:.4f}.")
    d.author_note("Summarise the key findings and lessons learned.")

    d.h("References")
    for i, ref in enumerate(REFERENCES, 1):
        d.p(f"[{i}] {ref}")
    return d.save(out)


# ----------------------------------------------------------------------------- presentation
def build_presentation(config: dict[str, Any], data: dict[str, Any], missing: list[str], out: Path) -> Path:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    figs = data["figures"]
    ink, accent = RGBColor(0x19, 0x19, 0x19), RGBColor(0x25, 0x7D, 0xE0)

    def slide(title, bullets=None, image=None, note=None):
        s = prs.slides.add_slide(blank)
        tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.9)).text_frame
        tb.text = title
        tb.paragraphs[0].runs[0].font.size = Pt(30)
        tb.paragraphs[0].runs[0].font.bold = True
        tb.paragraphs[0].runs[0].font.color.rgb = ink
        left_w = Inches(6.0) if image else Inches(12)
        if bullets:
            body = s.shapes.add_textbox(Inches(0.6), Inches(1.4), left_w, Inches(5.6)).text_frame
            body.word_wrap = True
            for i, b in enumerate(bullets):
                para = body.paragraphs[0] if i == 0 else body.add_paragraph()
                para.text = "• " + b
                para.space_after = Pt(10)
                para.runs[0].font.size = Pt(17)
                para.runs[0].font.color.rgb = ink
        if image is not None:
            if Path(image).exists():
                left = Inches(6.8) if bullets else Inches(1.5)
                s.shapes.add_picture(str(image), left, Inches(1.4), height=Inches(5.6))
            else:
                box = s.shapes.add_textbox(Inches(7), Inches(3), Inches(5), Inches(1)).text_frame
                box.text = f"[PENDING] {Path(image).name}"
        if note:
            box = s.shapes.add_textbox(Inches(0.6), Inches(6.8), Inches(12), Inches(0.5)).text_frame
            box.text = note
            box.paragraphs[0].runs[0].font.size = Pt(12)
            box.paragraphs[0].runs[0].font.color.rgb = accent
        return s

    names = config["dataset"]["class_names"]
    stats, splits, comp, best = data["stats"], data["splits"], data["comparison"], data["model_card"]
    slide("Retinal Disease Detection Using Deep Learning on OCT Images",
          ["Four-class OCT classification: CNV, DME, DRUSEN, NORMAL", "Dataset: OCT2017 (Hugging Face)",
           "PyTorch - transfer learning - Grad-CAM - Streamlit"] + (["[PENDING] " + "; ".join(missing)] if missing else []))
    slide("Objectives", ["Analyse the authentic OCT2017 dataset", "NumPy neural network from scratch",
                         "Custom CNN + hyperparameter and regularisation study",
                         "ResNet18, VGG16, MobileNetV2, DenseNet121 (frozen & fine-tuned)",
                         "Evaluation, Grad-CAM, misclassification analysis", "Streamlit application"])
    if stats:
        slide("Dataset", [f"{stats['total_records']:,} records, {stats['unreadable_images']} unreadable"] +
              [f"{c}: {stats['class_counts'][c]:,} ({stats['class_percent'][c]:.1f}%)" for c in names] +
              [f"{stats['distinct_dimensions']} distinct image sizes"],
              figs / "dataset" / "class_distribution_counts.png")
        slide("Sample images", None, figs / "dataset" / f"samples_{names[0]}.png")
    if splits:
        audit = splits["overlap_audit_before_policy"]
        slide("Splits and leakage control",
              [f"Official test set unchanged: {splits['official_test_images']:,} images",
               f"Train/test shared patients before policy: {_fmt(audit.get('shared_patients'))}",
               f"Policy: {splits['overlap_policy']}", f"Validation: {splits['validation_method']}",
               splits["post_split_checks"]["statement"]], figs / "dataset" / "final_split_distribution.png")
    slide("Methodology", ["Grayscale, resized cache; train-only augmentation; class-weighted loss",
                          "Staged custom-CNN tuning on a documented training subset",
                          "Transfer learning: frozen feature extraction vs full fine-tuning",
                          "Selection by validation macro-F1; official test set used only for final evaluation",
                          "Checkpoint/resume on Google Drive across Colab sessions"])
    if data["numpy"]:
        slide("NumPy network from scratch", [f"Gradient check passed: {data['numpy']['gradient_check']['passed']}",
                                             "ReLU vs Sigmoid vs Tanh; SGD vs Momentum vs Adam"],
              figs / "numpy_nn" / "activations.png")
    if data["tuning"]["cnn_grid"] is not None:
        slide("Custom CNN tuning", None, figs / "tuning" / "cnn_grid_heatmap.png")
    if data["tuning"]["cnn_regularisation"] is not None:
        slide("Regularisation ablation", None, figs / "tuning" / "cnn_regularisation_bars.png")
    if comp is not None and not comp.empty:
        slide("Model comparison", [f"{r['model']}: val F1 {r['val_macro_f1']:.3f}, test acc {r['test_accuracy']:.3f}"
                                   for _, r in comp.head(9).iterrows()], figs / "comparison" / "test_macro_f1.png")
    if best:
        ev = data["results"] / "evaluation" / best["experiment"]
        slide(f"Best model: {best['experiment'].split('__', 1)[1]}", None, ev / "confusion_matrix.png",
              "Selected by validation macro-F1")
        slide("Grad-CAM explanations", None, ev / "gradcam" / "gradcam_correct.png")
        slide("Misclassification analysis", None, ev / "misclassified_gallery.png")
    slide("Streamlit application", ["Upload OCT image -> validation -> preview", "Predicted category + confidence",
                                    "Probabilities for all classes + Grad-CAM", "Educational-prototype disclaimer"])
    slide("Challenges", ["Large dataset vs Colab GPU time -> cached preprocessing, resumable runs",
                         "Patient leakage risk -> audit, explicit policy, patient-grouped validation",
                         "Class imbalance -> class-weighted loss"])
    slide("Future improvements", ["External validation", "Volume-level classification", "Calibration & uncertainty",
                                  "More disease categories"])
    slide("Conclusion", ["Complete, reproducible OCT classification workflow",
                         "All numbers in this deck come from the pipeline's result files",
                         "Educational prototype - not a clinical diagnostic tool"])
    prs.save(out)
    return out


def build_all(config: dict[str, Any], allow_partial: bool = False, out_dir: Path | None = None) -> list[Path]:
    data = gather(config)
    missing = check_complete(data, allow_partial)
    out_dir = Path(out_dir or PROJECT_ROOT / "docs")
    out_dir.mkdir(parents=True, exist_ok=True)
    return [build_report(config, data, missing, out_dir / "report.docx"),
            build_presentation(config, data, missing, out_dir / "presentation.pptx")]
