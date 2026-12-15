"""Unified evaluation protocol, sanity checks, bootstrap CIs, and error analysis."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from .classic import extract_classic_features
from .config import CLASSES, CLASS_DESCRIPTIONS, SEED
from .data import read_rgb_image
from .textures_ml import extract_texture_bundle


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute unified classification metrics for Variant 3."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(len(CLASSES)))

    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    roc_auc = np.nan
    pr_auc = np.nan
    if y_proba is not None:
        y_bin = label_binarize(y_true, classes=labels)
        present = y_bin.sum(axis=0) > 0
        if present.sum() >= 2:
            try:
                roc_auc = float(roc_auc_score(y_bin[:, present], y_proba[:, present], average="macro"))
            except ValueError:
                roc_auc = np.nan
            try:
                pr_auc = float(average_precision_score(y_bin[:, present], y_proba[:, present], average="macro"))
            except ValueError:
                pr_auc = np.nan

    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "roc_auc_ovr": roc_auc,
        "pr_auc_macro": pr_auc,
        "per_class_f1": {CLASSES[i]: float(per_class_f1[i]) for i in range(len(CLASSES))},
        "confusion_matrix": cm,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = SEED,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute 95% bootstrap confidence intervals over independent test patches."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = len(y_true)
    rng = np.random.default_rng(seed)

    f1_samples = np.empty(n_bootstrap, dtype=np.float64)
    bacc_samples = np.empty(n_bootstrap, dtype=np.float64)
    acc_samples = np.empty(n_bootstrap, dtype=np.float64)
    labels = list(range(len(CLASSES)))

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        f1_samples[b] = f1_score(yt, yp, labels=labels, average="macro", zero_division=0)
        bacc_samples[b] = balanced_accuracy_score(yt, yp)
        acc_samples[b] = accuracy_score(yt, yp)

    def _summarize(arr):
        return (
            float(np.mean(arr)),
            float(np.percentile(arr, 2.5)),
            float(np.percentile(arr, 97.5)),
        )

    return {
        "macro_f1": _summarize(f1_samples),
        "balanced_accuracy": _summarize(bacc_samples),
        "accuracy": _summarize(acc_samples),
    }


def run_sanity_checks() -> Dict[str, str]:
    """Execute mandatory pre-experiment sanity checks (Section 16.8.3)."""
    checks = {}

    # 1. Identical predictions must yield exact 1.0 on F1, balanced accuracy, accuracy
    y_id = np.repeat(np.arange(len(CLASSES)), 5)
    probs_id = np.eye(len(CLASSES), dtype=np.float32)[y_id]
    m_id = compute_metrics(y_id, y_id, probs_id)
    assert np.isclose(m_id["macro_f1"], 1.0), "Metric check failed: macro_f1 != 1.0"
    assert np.isclose(m_id["balanced_accuracy"], 1.0), "Metric check failed: balanced_accuracy != 1.0"
    assert np.isclose(m_id["accuracy"], 1.0), "Metric check failed: accuracy != 1.0"
    assert np.isclose(m_id["roc_auc_ovr"], 1.0), "Metric check failed: roc_auc != 1.0"
    checks["identical_metrics"] = "PASS (macro-F1=1.0, BalAcc=1.0, ROC-AUC=1.0)"

    # 2. Empty (all-black) and uniform (all-white) patches must not crash or yield NaN
    for label, arr in [
        ("black", np.zeros((224, 224, 3), dtype=np.uint8)),
        ("white", np.full((224, 224, 3), 255, dtype=np.uint8)),
    ]:
        f_cl = extract_classic_features(arr, postprocess=True)
        assert not np.isnan(f_cl).any() and not np.isinf(f_cl).any(), f"Invalid classic features on {label}"
        tb = extract_texture_bundle(arr, win=15)
        for k, v in tb.items():
            assert not np.isnan(v).any() and not np.isinf(v).any(), f"Invalid texture {k} on {label}"
    checks["empty_and_uniform_images"] = "PASS (no NaN/Inf on 0-only and 255-only patches)"

    # 3. Categorical mask resize must preserve discrete class IDs via INTER_NEAREST
    cat_mask = np.zeros((64, 64), dtype=np.uint8)
    cat_mask[:32, :32] = 1
    cat_mask[32:, 32:] = 8
    resized_mask = cv2.resize(cat_mask, (32, 32), interpolation=cv2.INTER_NEAREST)
    assert set(np.unique(resized_mask)).issubset({0, 1, 8}), "Nearest-neighbor mask resize leaked values"
    checks["categorical_resize_nearest"] = "PASS (exact discrete label preservation)"

    return checks


def format_ci(metric_val: float, ci_tuple: Tuple[float, float, float]) -> str:
    """Format point estimate with 95% CI."""
    _, lo, hi = ci_tuple
    return f"{metric_val:.4f} [{lo:.4f}; {hi:.4f}]"


def build_summary_table(results_dict: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    """Assemble Table 16.5 comparing the three mandatory approaches."""
    rows = []
    for name, res in results_dict.items():
        m = res["metrics"]
        ci = res["ci"]
        t = res["timings"]
        rows.append(
            {
                "Подход": name,
                "Macro-F1 (95% ДИ) ↑": format_ci(m["macro_f1"], ci["macro_f1"]),
                "Balanced Acc (95% ДИ) ↑": format_ci(m["balanced_accuracy"], ci["balanced_accuracy"]),
                "Accuracy ↑": f"{m['accuracy']:.4f}",
                "ROC-AUC (OvR) ↑": f"{m['roc_auc_ovr']:.4f}" if not np.isnan(m["roc_auc_ovr"]) else "—",
                "PR-AUC (macro) ↑": f"{m['pr_auc_macro']:.4f}" if not np.isnan(m["pr_auc_macro"]) else "—",
                "Подготовка/признаки, с": f"{t.get('prep_sec', 0.0):.2f}",
                "Обучение, с": f"{t.get('train_sec', 0.0):.2f}",
                "Инференс (test), с": f"{t.get('infer_sec', 0.0):.2f}",
                "мс / патч ↓": f"{t.get('ms_per_img', 0.0):.2f}",
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrices(results_dict: Dict[str, Dict[str, object]], figsize=(19, 5.5)):
    """Plot row-normalized confusion matrices side by side for all 3 approaches."""
    n = len(results_dict)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results_dict.items()):
        cm = res["metrics"]["confusion_matrix"].astype(np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{name}\nMacro-F1 = {res['metrics']['macro_f1']:.4f}", fontsize=11)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")

    plt.tight_layout()
    return fig


def plot_comparison_bars(results_dict: Dict[str, Dict[str, object]], figsize=(10, 4.8)):
    """Plot grouped bar chart with 95% bootstrap error bars for Macro-F1 and Balanced Accuracy."""
    names = list(results_dict.keys())
    x = np.arange(len(names))
    width = 0.34

    f1_vals = [results_dict[k]["metrics"]["macro_f1"] for k in names]
    f1_err = [
        [results_dict[k]["metrics"]["macro_f1"] - results_dict[k]["ci"]["macro_f1"][1] for k in names],
        [results_dict[k]["ci"]["macro_f1"][2] - results_dict[k]["metrics"]["macro_f1"] for k in names],
    ]

    bacc_vals = [results_dict[k]["metrics"]["balanced_accuracy"] for k in names]
    bacc_err = [
        [results_dict[k]["metrics"]["balanced_accuracy"] - results_dict[k]["ci"]["balanced_accuracy"][1] for k in names],
        [results_dict[k]["ci"]["balanced_accuracy"][2] - results_dict[k]["metrics"]["balanced_accuracy"] for k in names],
    ]

    fig, ax = plt.subplots(figsize=figsize)
    b1 = ax.bar(x - width / 2, f1_vals, width, yerr=f1_err, capsize=5, label="Macro-F1 (95% ДИ)", color="#3b75af")
    b2 = ax.bar(x + width / 2, bacc_vals, width, yerr=bacc_err, capsize=5, label="Balanced Accuracy (95% ДИ)", color="#ef8636")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h + 0.015), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Значение метрики (выше = лучше)")
    ax.set_title("Сводное сравнение трёх подходов на независимой тестовой выборке")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    return fig


# Domain-meaningful error taxonomy for colorectal H&E histology (Section 16.9)
ERROR_CATEGORIES = {
    ("STR", "MUS"): "Эозинофильное сходство волокон (строма vs гладкая мышца)",
    ("MUS", "STR"): "Эозинофильное сходство волокон (гладкая мышца vs строма)",
    ("NORM", "TUM"): "Железистый эпителий (нормальная крипта vs аденокарцинома)",
    ("TUM", "NORM"): "Железистый эпителий (аденокарцинома vs нормальная крипта)",
    ("ADI", "BACK"): "Низкий контраст / преобладание белого фона (жир vs фон)",
    ("BACK", "ADI"): "Низкий контраст / преобладание белого фона (фон vs жир)",
    ("DEB", "MUC"): "Фрагментированная структура и слабая окраска (детрит vs слизь)",
    ("MUC", "DEB"): "Фрагментированная структура и слабая окраска (слизь vs детрит)",
    ("DEB", "STR"): "Неоднородный распад и волокнистые включения (детрит vs строма)",
    ("STR", "DEB"): "Неоднородный распад и волокнистые включения (строма vs детрит)",
    ("LYM", "TUM"): "Высокая плотность перекрывающихся тёмных ядер (лимфоциты vs опухоль)",
    ("TUM", "LYM"): "Высокая плотность перекрывающихся тёмных ядер (опухоль vs лимфоциты)",
}


def categorize_error(true_cls: str, pred_cls: str) -> str:
    return ERROR_CATEGORIES.get(
        (true_cls, pred_cls),
        f"Смешение морфологии / сдвиг окрашивания ({true_cls} -> {pred_cls})",
    )


def summarize_error_pairs(y_true: np.ndarray, y_pred: np.ndarray, top_k: int = 8) -> pd.DataFrame:
    """Return top-k most frequent confusion pairs with histopathological error causes."""
    wrong_mask = y_true != y_pred
    pairs = {}
    for yt, yp in zip(y_true[wrong_mask], y_pred[wrong_mask]):
        key = (CLASSES[int(yt)], CLASSES[int(yp)])
        pairs[key] = pairs.get(key, 0) + 1

    sorted_pairs = sorted(pairs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    total_err = int(wrong_mask.sum())
    rows = []
    for (t_cls, p_cls), cnt in sorted_pairs:
        rows.append(
            {
                "Истинный класс": t_cls,
                "Предсказанный класс": p_cls,
                "Число ошибок": cnt,
                "Доля от всех ошибок, %": f"{100.0 * cnt / max(total_err, 1):.1f}%",
                "Содержательная причина": categorize_error(t_cls, p_cls),
            }
        )
    return pd.DataFrame(rows)


def plot_error_and_success_examples(
    test_paths: List[Path],
    y_true: np.ndarray,
    preds_map: Dict[str, np.ndarray],
    probas_map: Dict[str, np.ndarray],
    focus_method: str,
    n_success: int = 4,
    n_errors: int = 8,
):
    """Plot characteristic successes and high-confidence / hard failures across methods."""
    y_pred = preds_map[focus_method]
    y_proba = probas_map[focus_method]
    confs = y_proba[np.arange(len(y_true)), y_pred]

    # Pick successes from distinct classes
    succ_idxs = []
    for cls_idx in range(len(CLASSES)):
        cand = np.where((y_true == cls_idx) & (y_pred == cls_idx))[0]
        if len(cand) > 0:
            succ_idxs.append(int(cand[np.argmax(confs[cand])]))
        if len(succ_idxs) >= n_success:
            break

    # Pick diverse error examples (different true->pred pairs with highest confidence)
    err_candidates = np.where(y_true != y_pred)[0]
    err_order = err_candidates[np.argsort(-confs[err_candidates])]
    err_idxs = []
    seen_pairs = set()
    for idx in err_order:
        pair = (int(y_true[idx]), int(y_pred[idx]))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            err_idxs.append(int(idx))
        if len(err_idxs) >= n_errors:
            break
    if len(err_idxs) < n_errors:
        for idx in err_order:
            if int(idx) not in err_idxs:
                err_idxs.append(int(idx))
            if len(err_idxs) >= n_errors:
                break

    total = len(succ_idxs) + len(err_idxs)
    ncols = 4
    nrows = int(np.ceil(total / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.8 * nrows))
    axes = np.atleast_2d(axes).ravel()

    items = [("УСПЕХ", i) for i in succ_idxs] + [("ОШИБКА", i) for i in err_idxs]
    for ax, (tag, idx) in zip(axes, items):
        img = read_rgb_image(test_paths[idx])
        t_cls = CLASSES[int(y_true[idx])]
        p_cls = CLASSES[int(y_pred[idx])]
        other_str = " | ".join(
            f"{m[:4]}:{CLASSES[int(preds_map[m][idx])]}" for m in preds_map.keys()
        )
        color = "darkgreen" if tag == "УСПЕХ" else "crimson"
        ax.imshow(img)
        ax.set_title(
            f"[{tag}] True: {t_cls} -> {p_cls} (p={confs[idx]:.2f})\n{other_str}",
            color=color,
            fontsize=8.5,
        )
        ax.axis("off")

    for ax in axes[len(items):]:
        ax.axis("off")

    plt.suptitle(f"Характерные успехи и ошибки ({focus_method}, масштаб 224x224 px ≈ 112x112 мкм)", fontsize=12, y=1.01)
    plt.tight_layout()
    return fig
