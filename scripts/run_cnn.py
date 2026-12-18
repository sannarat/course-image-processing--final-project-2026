"""Standalone runner for Approach 3: PyTorch ResNet18 Transfer Learning (Member 3 - RTX 4060 Laptop)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cnn import train_and_evaluate_cnn
from src.config import ARTIFACTS_DIR, DEFAULT_MODE, MODE_PRESETS, SEED, check_env, set_global_seed
from src.data import prepare_splits, resolve_paths
from src.evaluation import bootstrap_ci, compute_metrics


def main():
    parser = argparse.ArgumentParser(description="Run Approach 3 (PyTorch ResNet18) independently.")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=["full", "balanced_fast", "dev"])
    parser.add_argument("--auto-download", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    set_global_seed(SEED)
    check_env()

    preset = MODE_PRESETS[args.mode]
    epochs = args.epochs or preset["cnn_epochs"]
    batch_size = args.batch_size or preset["cnn_batch_size"]

    splits = prepare_splits(mode=args.mode, auto_download=args.auto_download)
    train_paths, val_paths, test_paths = (
        resolve_paths(splits["train"]),
        resolve_paths(splits["val"]),
        resolve_paths(splits["test"]),
    )
    y_train = splits["train"]["label"].to_numpy()
    y_val = splits["val"]["label"].to_numpy()
    y_test = splits["test"]["label"].to_numpy()

    out_dir = ARTIFACTS_DIR / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "resnet18_best.pth"

    res = train_and_evaluate_cnn(
        train_paths=train_paths, y_train=y_train,
        val_paths=val_paths, y_val=y_val,
        test_paths=test_paths, y_test=y_test,
        epochs=epochs, batch_size=batch_size,
        input_size=224, use_augmentation=True,
        checkpoint_path=ckpt_path,
    )

    metrics = compute_metrics(y_test, res["y_pred"], res["y_proba"])
    ci = bootstrap_ci(y_test, res["y_pred"], n_bootstrap=300 if args.mode == "dev" else 1000)

    np.savez_compressed(out_dir / "cnn_outputs.npz", y_pred=res["y_pred"], y_proba=res["y_proba"])
    summary = {
        "approach": f"CNN ResNet18 ({res['device']})",
        "best_epoch": res["best_epoch"],
        "best_val_f1": res["best_val_f1"],
        "history": res["history"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "accuracy": metrics["accuracy"],
        "roc_auc_ovr": metrics["roc_auc_ovr"],
        "pr_auc_macro": metrics["pr_auc_macro"],
        "ci": ci,
        "timings": {
            "prep_sec": 0.0,
            "train_sec": res["train_time_sec"],
            "infer_sec": res["infer_time_sec"],
            "ms_per_img": 1000.0 * res["infer_time_sec"] / len(y_test),
        },
    }
    (out_dir / "cnn_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ResNet18] Test Macro-F1: {metrics['macro_f1']:.4f} | Balanced Acc: {metrics['balanced_accuracy']:.4f} | {summary['timings']['ms_per_img']:.2f} ms/img")


if __name__ == "__main__":
    main()
