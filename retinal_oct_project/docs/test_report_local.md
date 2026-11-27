# Test report

Generated 2026-11-27T15:47:55 from `junit_local.xml`.
Python 3.13.18 on Linux-6.18.44-fc-v880-x86_64-with-glibc2.39. Local build environment: PyTorch and the dataset are NOT available here, so PyTorch code-path and integration tests were not performed; run the notebook test cell in Colab for the full report.

**Summary:** 64 passed, 0 failed, 0 errors, 8 not performed (skipped).

Unit and PyTorch code-path tests verify the implementation with small fixtures; they are not model experiments and their inputs are never reported as results.

| Category | Module | Test case | Expected result | Actual result | Status |
|---|---|---|---|---|---|
| PyTorch code path (random weights) | test_torch_code | (all tests in module) | (all tests in module) | collection skipped | not performed |
| Integration (real OCT2017 outputs) | test_real_dataset | test_labels_are_official_classes | labels are official classes | Real split manifest not found - run the audit and splits stages first | not performed |
| Integration (real OCT2017 outputs) | test_real_dataset | test_official_test_set_unchanged | official test set unchanged | Real split manifest not found - run the audit and splits stages first | not performed |
| Integration (real OCT2017 outputs) | test_real_dataset | test_no_original_test_image_in_train_or_val | no original test image in train or val | Real split manifest not found - run the audit and splits stages first | not performed |
| Integration (real OCT2017 outputs) | test_real_dataset | test_patient_separation_claim_matches_data | patient separation claim matches data | Real split manifest not found - run the audit and splits stages first | not performed |
| Integration (real OCT2017 outputs) | test_real_dataset | test_tuning_subset_is_training_only | tuning subset is training only | Real split manifest not found - run the audit and splits stages first | not performed |
| Integration (real OCT2017 outputs) | test_real_dataset | test_cache_matches_manifest | cache matches manifest | Real split manifest not found - run the audit and splits stages first | not performed |
| Integration (real OCT2017 outputs) | test_real_dataset | test_predictor_on_real_test_images | predictor on real test images | Real split manifest not found - run the audit and splits stages first | not performed |
| Unit (code correctness, fixtures) | test_data_logic | test_pick_column_auto_and_explicit | pick column auto and explicit | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_normalise_label_classlabel_and_string | normalise label classlabel and string | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_normalise_split | normalise split | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_parse_filename[CNV-1016042-1.jpeg-expected0] | parse filename [CNV-1016042-1.jpeg-expected0] | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_parse_filename[train/DRUSEN/DRUSEN-9894035-2.jpeg-expected1] | parse filename [train/DRUSEN/DRUSEN-9894035-2.jpeg-expected1] | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_parse_filename[normal-123-45.JPG-expected2] | parse filename [normal-123-45.JPG-expected2] | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_parse_filename[random.png-expected3] | parse filename [random.png-expected3] | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_parse_filename[None-expected4] | parse filename [None-expected4] | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_normalise_field_id | normalise field id | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_verify_patient_ids_filename_source | verify patient ids filename source | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_verify_patient_ids_flags_disagreement | verify patient ids flags disagreement | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_verify_patient_ids_incomplete | verify patient ids incomplete | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_inspect_readable_image | inspect readable image | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_inspect_corrupt_and_missing | inspect corrupt and missing | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_duplicate_summary_cross_split | duplicate summary cross split | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_resize_shape_and_dtype[squash] | resize shape and dtype [squash] | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_resize_shape_and_dtype[pad] | resize shape and dtype [pad] | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_resize_rejects_unknown_mode | resize rejects unknown mode | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_audit_detects_shared_patient | audit detects shared patient | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_overlap_requires_decision | overlap requires decision | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_exclude_policy_keeps_test_untouched | exclude policy keeps test untouched | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_report_only_policy_flags_not_verified | report only policy flags not verified | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_clean_split_is_patient_grouped | clean split is patient grouped | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_unverified_patients_stop_unless_allowed | unverified patients stop unless allowed | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_unreadable_images_are_excluded_and_counted | unreadable images are excluded and counted | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_tuning_subset_only_from_train | tuning subset only from train | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_statistics_counts | statistics counts | as expected | passed |
| Unit (code correctness, fixtures) | test_data_logic | test_pixel_mean_std | pixel mean std | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_relu_forward_backward | relu forward backward | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_sigmoid_stable_and_derivative | sigmoid stable and derivative | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_tanh_derivative | tanh derivative | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_activation_derivative_matches_finite_difference[relu] | activation derivative matches finite difference [relu] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_activation_derivative_matches_finite_difference[sigmoid] | activation derivative matches finite difference [sigmoid] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_activation_derivative_matches_finite_difference[tanh] | activation derivative matches finite difference [tanh] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_unknown_activation_raises | unknown activation raises | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_softmax_rows_sum_to_one | softmax rows sum to one | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_cross_entropy_value_and_gradient | cross entropy value and gradient | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_weighted_cross_entropy_changes_loss | weighted cross entropy changes loss | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_bce_gradient_sign | bce gradient sign | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_backprop_matches_numerical_gradient[relu] | backprop matches numerical gradient [relu] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_backprop_matches_numerical_gradient[sigmoid] | backprop matches numerical gradient [sigmoid] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_backprop_matches_numerical_gradient[tanh] | backprop matches numerical gradient [tanh] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_optimizers_reduce_quadratic[SGD] | optimizers reduce quadratic [SGD] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_optimizers_reduce_quadratic[Momentum] | optimizers reduce quadratic [Momentum] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_optimizers_reduce_quadratic[Adam] | optimizers reduce quadratic [Adam] | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_weight_decay_shrinks_weights | weight decay shrinks weights | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_mlp_learns_separable_fixture | mlp learns separable fixture | as expected | passed |
| Unit (code correctness, fixtures) | test_numpy_nn | test_perceptron_learns_linear_fixture | perceptron learns linear fixture | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_registry_contains_every_required_experiment | registry contains every required experiment | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_ids_are_unique | ids are unique | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_inheritance_requires_completed_group | inheritance requires completed group | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_inheritance_uses_best_validation_run | inheritance uses best validation run | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_frozen_params_win_on_resume | frozen params win on resume | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_metrics_perfect_and_confused | metrics perfect and confused | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_metrics_missing_class_does_not_crash | metrics missing class does not crash | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_valid_grayscale_upload | valid grayscale upload | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_invalid_uploads[-a.png-empty] | invalid uploads [-a.png-empty] | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_invalid_uploads[not an image-a.png-could not be read] | invalid uploads [not an image-a.png-could not be read] | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_invalid_uploads[\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01,\x00\x00\x00\xc8\x08\x00\x00\x00\x00w\xb4\x83\x89\x00\x00\x01\xaeIDATx^\xed\xd21\x11\x000\x0c\x03\xb1\xb4X\xcb\x1fC)\xe4wi\xf6\xf4\xe7\xf3\x86\xad\xbb\x1d2b\x15\x9e\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\|\x8d\xd0\x01\xf4\xb4\xee\xdd\x00\x00\x00\x00\x00IEND\xaeB`\x82-a.gif-Unsupported] | invalid uploads [\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01,\x00\x00\x00\xc8\x08\x00\x00\x00\x00w\xb4\x83\x89\x00\x00\x01\xaeIDATx^\xed\xd21\x11\x000\x0c\x03\xb1\xb4X\xcb\x1fC)\xe4wi\xf6\xf4\xe7\xf3\x86\xad\xbb\x1d2b\x15\x9e\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\x88\x15\|\x8d\xd0\x01\xf4\xb4\xee\xdd\x00\x00\x00\x00\x00IEND\xaeB`\x82-a.gif-Unsupported] | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_invalid_uploads[\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x14\x00\x00\x00\x14\x08\x00\x00\x00\x00\xa8\xe2B\xd1\x00\x00\x00\x16IDATx^cLa\xc0\x04LX\xc4F\x05\xd1\x01\xddB\t\x00\xc6 \x00\x8c\xbbk\x88\x05\x00\x00\x00\x00IEND\xaeB`\x82-a.png-too small] | invalid uploads [\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x14\x00\x00\x00\x14\x08\x00\x00\x00\x00\xa8\xe2B\xd1\x00\x00\x00\x16IDATx^cLa\xc0\x04LX\xc4F\x05\xd1\x01\xddB\t\x00\xc6 \x00\x8c\xbbk\x88\x05\x00\x00\x00\x00IEND\xaeB`\x82-a.png-too small] | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_colour_image_warns | colour image warns | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_numpy_experiment_pipeline_runs | numpy experiment pipeline runs | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_report_refuses_without_results | report refuses without results | as expected | passed |
| Unit (code correctness, fixtures) | test_pipeline_logic | test_partial_report_marks_everything_pending | partial report marks everything pending | as expected | passed |
