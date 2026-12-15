"""Approach 2: Texture features (mandatory Laws' energy masks + GLCM + LBP) & Classical ML."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import N_JOBS, SEED
from .data import read_rgb_image

_L5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32)
_E5 = np.array([-1.0, -2.0, 0.0, 2.0, 1.0], dtype=np.float32)
_S5 = np.array([-1.0, 0.0, 2.0, 0.0, -1.0], dtype=np.float32)
_R5 = np.array([1.0, -4.0, 6.0, -4.0, 1.0], dtype=np.float32)
_W5 = np.array([-1.0, 2.0, 0.0, -2.0, 1.0], dtype=np.float32)

LAWS_GROUPS: Dict[str, List[Tuple[str, np.ndarray, np.ndarray]]] = {
    "edge": [
        ("L5E5", _L5, _E5),
        ("E5L5", _E5, _L5),
        ("E5E5", _E5, _E5),
    ],
    "spot": [
        ("L5S5", _L5, _S5),
        ("S5L5", _S5, _L5),
        ("S5S5", _S5, _S5),
    ],
    "ripple_wave": [
        ("L5R5", _L5, _R5),
        ("R5L5", _R5, _L5),
        ("R5R5", _R5, _R5),
        ("W5W5", _W5, _W5),
    ],
    "cross": [
        ("E5S5", _E5, _S5),
        ("S5E5", _S5, _E5),
        ("E5R5", _E5, _R5),
        ("R5E5", _R5, _E5),
    ],
}


def _build_laws_kernels() -> Dict[str, List[Tuple[str, np.ndarray]]]:
    grouped = {}
    for group_name, specs in LAWS_GROUPS.items():
        kernels = []
        for k_name, a, b in specs:
            k = np.outer(a, b).astype(np.float32)
            k = k - k.mean()
            kernels.append((k_name, k))
        grouped[group_name] = kernels
    return grouped


_PRECOMPUTED_LAWS = _build_laws_kernels()


def compute_laws_energy_map(rgb: np.ndarray, kernel_name: str = "L5E5", win: int = 15) -> np.ndarray:
    """Return a single 2D Laws' texture energy map for visualization."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_zm = gray - cv2.boxFilter(gray, ddepth=-1, ksize=(win, win), normalize=True)
    for kernels in _PRECOMPUTED_LAWS.values():
        for k_name, k in kernels:
            if k_name == kernel_name:
                resp = cv2.filter2D(gray_zm, cv2.CV_32F, k)
                return cv2.boxFilter(np.abs(resp), ddepth=-1, ksize=(win, win), normalize=True)
    raise ValueError(f"Неизвестное ядро Лавса: {kernel_name}")


def extract_color_only_features(rgb: np.ndarray) -> np.ndarray:
    """Extract 30 base color features (RGB + CIE Lab moments) for Ablation #2."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    rgb_f = rgb.astype(np.float32)
    feats = []
    for space in (rgb_f, lab):
        for c in range(3):
            ch = space[:, :, c]
            q10, q50, q90 = np.percentile(ch, [10, 50, 90])
            feats.extend([float(ch.mean()), float(ch.std()), float(q10), float(q50), float(q90)])
    return np.asarray(feats, dtype=np.float32)


def extract_laws_features(
    rgb: np.ndarray,
    win: int = 15,
    groups: Optional[Tuple[str, ...]] = None,
) -> np.ndarray:
    """Extract Laws' texture energy descriptors for selected kernel groups."""
    if groups is None:
        groups = tuple(LAWS_GROUPS.keys())
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_zm = gray - cv2.boxFilter(gray, ddepth=-1, ksize=(win, win), normalize=True)

    feats = []
    for g in groups:
        for _, k in _PRECOMPUTED_LAWS[g]:
            resp = cv2.filter2D(gray_zm, cv2.CV_32F, k)
            energy = cv2.boxFilter(np.abs(resp), ddepth=-1, ksize=(win, win), normalize=True)
            q10, q90 = np.percentile(energy, [10, 90])
            feats.extend([float(energy.mean()), float(energy.std()), float(q90 - q10)])
    return np.asarray(feats, dtype=np.float32)


def extract_glcm_lbp_features(rgb: np.ndarray) -> np.ndarray:
    """Extract rotation-invariant Haralick GLCM + Uniform LBP texture descriptors."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_small = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA) if gray.shape[0] > 112 else gray

    quant = (gray_small // 16).astype(np.uint8)
    glcm = graycomatrix(
        quant,
        distances=[1, 3],
        angles=[0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=16,
        symmetric=True,
        normed=True,
    )
    glcm_feats = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        vals = graycoprops(glcm, prop)
        glcm_feats.extend(vals.mean(axis=1).tolist())

    lbp = local_binary_pattern(gray_small, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)

    return np.concatenate([np.asarray(glcm_feats, dtype=np.float32), hist.astype(np.float32)])


def extract_texture_bundle(
    rgb: np.ndarray,
    win: int = 15,
    resize_to: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Extract all feature blocks in a single pass for both main model and ablations."""
    if resize_to is not None and (rgb.shape[0] != resize_to or rgb.shape[1] != resize_to):
        rgb = cv2.resize(rgb, (resize_to, resize_to), interpolation=cv2.INTER_AREA)

    color = extract_color_only_features(rgb)

    # Compute zero-mean grayscale once and reuse across all 4 Laws' groups
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_zm = gray - cv2.boxFilter(gray, ddepth=-1, ksize=(win, win), normalize=True)
    laws_parts = {}
    for g, kernels in _PRECOMPUTED_LAWS.items():
        g_feats = []
        for _, k in kernels:
            resp = cv2.filter2D(gray_zm, cv2.CV_32F, k)
            energy = cv2.boxFilter(np.abs(resp), ddepth=-1, ksize=(win, win), normalize=True)
            q10, q90 = np.percentile(energy, [10, 90])
            g_feats.extend([float(energy.mean()), float(energy.std()), float(q90 - q10)])
        laws_parts[g] = np.asarray(g_feats, dtype=np.float32)

    glcm_lbp = extract_glcm_lbp_features(rgb)

    return {
        "color": color,
        "laws_edge": laws_parts["edge"],
        "laws_spot": laws_parts["spot"],
        "laws_ripple_wave": laws_parts["ripple_wave"],
        "laws_cross": laws_parts["cross"],
        "glcm_lbp": glcm_lbp,
    }


def _extract_bundle_batch(paths: List[Path], win: int, resize_to: Optional[int]) -> Dict[str, np.ndarray]:
    keys = ["color", "laws_edge", "laws_spot", "laws_ripple_wave", "laws_cross", "glcm_lbp"]
    accum = {k: [] for k in keys}
    for p in paths:
        b = extract_texture_bundle(read_rgb_image(p), win=win, resize_to=resize_to)
        for k in keys:
            accum[k].append(b[k])
    return {k: np.stack(accum[k], axis=0).astype(np.float32) for k in keys}


def extract_texture_dataset(
    paths: List[Path],
    win: int = 15,
    resize_to: Optional[int] = None,
    n_jobs: int = N_JOBS,
    batch_size: int = 256,
) -> Dict[str, np.ndarray]:
    """Parallelized extraction of color + grouped Laws + GLCM/LBP feature blocks."""
    chunks = [paths[i : i + batch_size] for i in range(0, len(paths), batch_size)]
    if n_jobs == 1 or len(chunks) <= 1:
        parts = [_extract_bundle_batch(ch, win, resize_to) for ch in chunks]
    else:
        parts = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_extract_bundle_batch)(ch, win, resize_to) for ch in chunks
        )
    keys = list(parts[0].keys())
    return {k: np.vstack([p[k] for p in parts]).astype(np.float32) for k in keys}


def assemble_feature_matrix(bundle: Dict[str, np.ndarray], include_keys: Tuple[str, ...]) -> np.ndarray:
    """Concatenate selected feature blocks cleanly without leakage."""
    return np.hstack([bundle[k] for k in include_keys]).astype(np.float32)


ALL_TEXTURE_KEYS = ("color", "laws_edge", "laws_spot", "laws_ripple_wave", "laws_cross", "glcm_lbp")
LAWS_ONLY_KEYS = ("laws_edge", "laws_spot", "laws_ripple_wave", "laws_cross")


def build_ml_candidates(seed: int = SEED, n_jobs: int = N_JOBS) -> Dict[str, Pipeline]:
    """Return candidate sklearn Pipelines (StandardScaler fit strictly on train)."""
    return {
        "LogReg (L2)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=seed)),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=20, min_samples_leaf=2, n_jobs=n_jobs, random_state=seed
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.08, max_depth=8, l2_regularization=1.0, random_state=seed
            )),
        ]),
    }


def select_best_ml_on_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = SEED,
    n_jobs: int = N_JOBS,
) -> Tuple[str, Pipeline, List[Dict[str, object]]]:
    """Fit candidate ML models strictly on train and pick best strictly on validation macro-F1."""
    candidates = build_ml_candidates(seed=seed, n_jobs=n_jobs)
    best_name = ""
    best_model = None
    best_f1 = -1.0
    results = []

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        results.append({"model": name, "val_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_name = name
            best_model = pipe

    return best_name, best_model, results
