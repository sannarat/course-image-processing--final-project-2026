"""Standalone runner for Approach 2: Texture features (Laws + GLCM + LBP) + ML (Member 2)."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ARTIFACTS_DIR, DEFAULT_MODE, N_JOBS, SEED, check_env, set_global_seed
from src.data import prepare_splits, resolve_paths
from src.evaluation import bootstrap_ci, compute_metrics
from src.textures_ml import (
    ALL_TEXTURE_KEYS,
    assemble_feature_matrix,
    extract_texture_dataset,
    select_best_ml_on_val,
)


def main():
    parser = argparse.ArgumentParser(description="Run Approach 2 (Textures + ML) independently.")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=["full", "balanced_fast", "dev"])
    parser.add_argument("--auto-download", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=N_JOBS)
    args = parser.parse_args()

    set_global_seed(SEED)
    check_env()

    splits = prepare_splits(mode=args.mode, auto_download=args.auto_download)
    train_paths, val_paths, test_paths = (
        resolve_paths(splits["train"]),
        resolve_paths(splits["val"]),
        resolve_paths(splits["test"]),
    )
    y_train = splits["train"]["label"].to_numpy()
    y_val = splits["val"]["label"].to_numpy()
    y_test = splits["test"]["label"].to_numpy()

    t0 = time.perf_counter()
    b_train = extract_texture_dataset(train_paths, win=15, n_jobs=args.n_jobs)
    b_val = extract_texture_dataset(val_paths, win=15, n_jobs=args.n_jobs)
    t_prep = time.perf_counter() - t0

    X_train = assemble_feature_matrix(b_train, ALL_TEXTURE_KEYS)
    X_val = assemble_feature_matrix(b_val, ALL_TEXTURE_KEYS)

    t0 = time.perf_counter()
    best_name, best_model, val_grid = select_best_ml_on_val(X_train, y_train, X_val, y_val, seed=SEED, n_jobs=args.n_jobs)
    t_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    b_test = extract_texture_dataset(test_paths, win=15, n_jobs=args.n_jobs)
    X_test = assemble_feature_matrix(b_test, ALL_TEXTURE_KEYS)
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)
    t_infer = time.perf_counter() - t0

    metrics = compute_metrics(y_test, y_pred, y_proba)
    ci = bootstrap_ci(y_test, y_pred, n_bootstrap=300 if args.mode == "dev" else 1000)

    out_dir = ARTIFACTS_DIR / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "textures_outputs.npz", y_pred=y_pred, y_proba=y_proba)
    summary = {
        "approach": f"Textures (Laws+GLCM+LBP) + {best_name}",
        "val_grid": val_grid,
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "accuracy": metrics["accuracy"],
        "roc_auc_ovr": metrics["roc_auc_ovr"],
        "pr_auc_macro": metrics["pr_auc_macro"],
        "ci": ci,
        "timings": {
            "prep_sec": t_prep,
            "train_sec": t_train,
            "infer_sec": t_infer,
            "ms_per_img": 1000.0 * t_infer / len(y_test),
        },
    }
    (out_dir / "textures_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Textures + {best_name}] Test Macro-F1: {metrics['macro_f1']:.4f} | Balanced Acc: {metrics['balanced_accuracy']:.4f} | {summary['timings']['ms_per_img']:.2f} ms/img")


if __name__ == "__main__":
    main()
