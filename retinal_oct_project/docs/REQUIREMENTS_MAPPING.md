# PDF requirement -> implementation mapping

| PDF section | Requirement | Implementation | Output after running |
|---|---|---|---|
| 1 Dataset | Obtain OCT2017 from Hugging Face | `data/hf_loader.py` (`chehablab/OCT2017`, commit recorded) | `results/dataset/acquisition.json` |
| 1 | Structure, formats, labels, class distribution, count per class | `data/schema.py`, `data/manifest.py`, `data/statistics.py` | `schema.json`, `dataset_statistics.json` |
| 2 Exploration | Sample images of all 4 classes | `data/visualize.sample_grid` | `figures/dataset/samples_*.png` |
| 2 | Dimensions, quality, variation | `integrity.py`, `statistics.py`, `visualize.dimension_analysis` | `image_dimensions.png`, unreadable/duplicate counts |
| 2 | Resize, tensors, normalisation, augmentation | `preprocessing/resize.py`, `transforms.py` | `preprocessing_preview.png` |
| 3 NN fundamentals | Perceptron / NN in NumPy | `numpy_nn/network.py` | `results/numpy_nn/` |
| 3 | ReLU, Sigmoid, Tanh | `numpy_nn/activations.py`, `experiment.py` | `activations.png` |
| 3 | Forward, loss, backprop | `network.py`, `losses.py`, `gradcheck.py` | gradient-check result |
| 3 | Optimisation techniques | `numpy_nn/optimizers.py` (SGD, Momentum, Adam, L2) | `optimizers.png`, `l2.png` |
| 4 Custom CNN | Conv, pooling, FC from scratch | `models/custom_cnn.py` | - |
| 4 | Activation and loss experiments | `cnn_activation`, `cnn_loss` groups | `results/tuning/*.csv` |
| 4 | Dataset and DataLoader | `preprocessing/dataset.py` | - |
| 4 | Batch sizes and learning rates | `cnn_grid` group (3 x 3) | `cnn_grid_heatmap.png` |
| 5 Transfer | ResNet18, VGG16, MobileNetV2, DenseNet121, ImageNet weights, 4-class head | `models/transfer.py` | - |
| 5 | Feature extraction vs fine-tuning | `transfer` group (8 runs) | comparison table |
| 5 | Compare architectures | `evaluation/stage.final_comparison` | `final_model_comparison.csv` |
| 6 Optimisation | Over/underfitting | train vs val curves per run, train-val gap column | `figures/tuning/*.png` |
| 6 | Dropout, L2, BatchNorm, early stopping | `cnn_regularisation` ablation (6 variants) | ablation table and plots |
| 6 | Hyperparameter tuning; custom vs pretrained | staged tuning, comparison table | - |
| 7 Evaluation | Unseen test images | official test split, final models only (guarded) | `evaluation/<id>/` |
| 7 | Accuracy, precision, recall, F1, confusion matrix | `evaluation/metrics.py`, `plots.py` | `test_metrics.json`, `confusion_matrix.png` |
| 7 | Compare all models | `final_comparison` | comparison figures |
| 7 | Misclassified images, improvements | `misclassification_analysis` | `misclassified_gallery.png` + report analysis |
| 8 Explainability | Grad-CAM, compare with originals, analyse | `explainability/gradcam.py`, `gradcam_figures`, `gradcam_model_comparison` | Grad-CAM figures |
| 9 Application | Streamlit, upload, category + confidence, preview, disclaimer | `app/streamlit_app.py`, `inference/predictor.py` | running app |
| 10 Documentation | Workflow docs, comparisons, save best model | README, `reporting/build.py`, `export_best` | `report.docx`, `presentation.pptx`, `models/` |
| Eval 2 | Training/validation loss and accuracy; regularisation effectiveness | trainer history, tuning tables | curves |
| Eval 3 | Independent test set; per-class consistency; bias | per-class metrics, recall gap, specificity | per-class charts |
| Eval 4 | Training/inference time, memory, standard-computer feasibility | `measure_efficiency` (GPU + CPU latency, params, size, peak GPU memory) | `efficiency.json` |
| Eval 5 | Upload works; correct display; invalid input handling | `validate_upload` + unit tests, app error handling | test report |
| Eval 6 | Do highlighted regions match retinal structures? | Grad-CAM figures + author analysis section | report |
| Guidelines | PEP 8, modules, comments, corrupted images, no leakage, Git, README, no data on GitHub | whole repo, `.gitignore`, integrity + splits modules | - |
| Deliverables | Code, model, report, metrics, Grad-CAM, app, PPT | all of the above | - |
