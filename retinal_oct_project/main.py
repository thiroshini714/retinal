"""Command-line entry point for every stage of the project.

    python main.py audit                      # acquire OCT2017, schema, integrity, stats, figures, cache
    python main.py splits                     # leakage audit + train/val/test + tuning subset
    python main.py numpy-nn                   # NumPy network from scratch (real OCT images)
    python main.py status                     # which experiments are done / pending
    python main.py train --group cnn_grid     # run (or resume) a group of experiments
    python main.py train --exp transfer__resnet18_finetune
    python main.py train --pending            # everything not yet completed, in dependency order
    python main.py evaluate                   # test-set evaluation of completed FINAL models
    python main.py analyse                    # tuning tables, comparison, misclassification, Grad-CAM
    python main.py export                     # save best model (selected by validation macro-F1)
    python main.py report                     # build docs/report.docx and docs/presentation.pptx from results

Set RETINA_OCT_WORK_DIR to change where data, checkpoints and results are stored.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from retina_oct.config import load_config  # noqa: E402


def cmd_audit(cfg, args):
    from retina_oct.data.stage import run_audit
    result = run_audit(cfg, num_proc=args.num_proc, rebuild=args.rebuild)
    print(json.dumps({"rows": result["statistics"]["total_records"],
                      "class_counts": result["statistics"]["class_counts"],
                      "unreadable": result["statistics"]["unreadable_images"],
                      "patient_ids_verified": result["patient_ids"]["verified"],
                      "patient_id_issues": result["patient_ids"]["issues"]}, indent=2))


def cmd_splits(cfg, args):
    from retina_oct.data.stage import run_splits
    result = run_splits(cfg)
    print(json.dumps({"overlap": result["splits"]["overlap_audit_before_policy"],
                      "policy": result["splits"]["overlap_policy"],
                      "split_counts": result["splits"]["split_counts"],
                      "checks": result["splits"]["post_split_checks"]}, indent=2, default=str))


def cmd_numpy(cfg, args):
    import numpy as np

    from retina_oct.data.manifest import ensure_local_cache
    from retina_oct.data.stage import load_split_manifest
    from retina_oct.numpy_nn.experiment import run_numpy_experiments
    res = run_numpy_experiments(cfg, load_split_manifest(cfg), np.load(ensure_local_cache(cfg), mmap_mode="r"))
    print("gradient check:", res["gradient_check"]["passed"], res["gradient_check"]["max_relative_error"])
    for name in ("activation_comparison", "optimizer_comparison", "l2_comparison"):
        print(name, {k: round(v["val_acc"][-1], 4) for k, v in res[name].items()})


def cmd_status(cfg, args):
    from retina_oct.training.runner import status_table
    import pandas as pd
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        print(status_table(cfg))


def cmd_train(cfg, args):
    from retina_oct.training import runner
    if args.exp:
        runner.run_experiments(cfg, args.exp)
    elif args.group:
        runner.run_group(cfg, args.group)
    elif args.pending:
        for group in runner.GROUP_ORDER:
            ids = runner.pending_ids(cfg, group)
            if ids:
                print(f"== {group}: {len(ids)} pending")
                runner.run_experiments(cfg, ids)
    else:
        raise SystemExit("Give --exp, --group or --pending")


def _completed_final_ids(cfg):
    from retina_oct.training.runner import status_table
    t = status_table(cfg)
    return t.loc[t["final"] & (t["state"] == "completed"), "id"].tolist()


def cmd_evaluate(cfg, args):
    from retina_oct.evaluation import stage
    for exp_id in args.exp or _completed_final_ids(cfg):
        m = stage.evaluate_on_test(cfg, exp_id)
        stage.measure_efficiency(cfg, exp_id)
        print(f"{exp_id}: test accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}")


def cmd_analyse(cfg, args):
    from retina_oct.evaluation import stage
    stage.tuning_tables(cfg)
    table = stage.final_comparison(cfg)
    if table.empty:
        print("No evaluated final models yet - run `train` and `evaluate` first.")
        return
    print(table.to_string(index=False))
    best = stage.select_best(cfg)
    print("Best by validation macro-F1:", best["id"])
    for exp_id in table["id"]:
        stage.misclassification_analysis(cfg, exp_id)
    stage.gradcam_figures(cfg, best["id"])
    stage.gradcam_model_comparison(cfg, table["id"].tolist())


def cmd_export(cfg, args):
    from retina_oct.evaluation.stage import export_best
    card = export_best(cfg)
    print("Exported", card["experiment"], "->", Path(cfg["paths"]["work_dir"]) / "export", "and models/")


def cmd_report(cfg, args):
    from retina_oct.reporting.build import build_all
    for path in build_all(cfg, allow_partial=args.allow_partial):
        print("wrote", path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--num-proc", type=int, default=None)
    p.add_argument("--rebuild", action="store_true")
    sub.add_parser("splits")
    sub.add_parser("numpy-nn")
    sub.add_parser("status")
    p = sub.add_parser("train")
    p.add_argument("--exp", nargs="+")
    p.add_argument("--group")
    p.add_argument("--pending", action="store_true")
    p = sub.add_parser("evaluate")
    p.add_argument("--exp", nargs="+")
    sub.add_parser("analyse")
    sub.add_parser("export")
    p = sub.add_parser("report")
    p.add_argument("--allow-partial", action="store_true", help="build even if some experiments are pending (they are listed as pending)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    {"audit": cmd_audit, "splits": cmd_splits, "numpy-nn": cmd_numpy, "status": cmd_status, "train": cmd_train,
     "evaluate": cmd_evaluate, "analyse": cmd_analyse, "export": cmd_export, "report": cmd_report}[args.command](cfg, args)


if __name__ == "__main__":
    main()
