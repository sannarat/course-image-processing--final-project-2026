"""Approach 1: Classical Computer Vision pipeline for H&E tissue classification.

Pipeline (no learned feature representations, no neural networks):
1. Ruifrok-Johnston H&E Optical Density Color Deconvolution -> physical Hematoxylin (nuclei)
   and Eosin (cytoplasm/stroma/muscle) stain maps.
2. Color space analysis in CIE Lab & HSV + white-background / bright-vacuole separation.
3. Nuclear segmentation:
   - RAW mode (ablation without post-processing): direct Otsu threshold + connected components.
   - FULL mode (with post-processing): Gaussian smoothing -> Otsu threshold -> morphological
     opening (3x3 ellipse) -> Euclidean distance transform -> local maxima markers ->
     OpenCV Watershed separation of touching nuclei -> area filtering (min_area tuned on val).
4. Structural gradient analysis: Canny edge density & Sobel structure-tensor anisotropy
   (distinguishes oriented muscle/stroma fibers from isotropic debris/lymphocytes).
5. Transparent Classical Decision Rule: Regularized Mahalanobis Prototype Classifier
   (computes per-class centroid and diagonal-shrunk covariance strictly on train; shrinkage
   and morphological min_area are tuned strictly on validation).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from joblib import Parallel, delayed
from scipy.special import logsumexp
from sklearn.metrics import f1_score

from .config import N_JOBS
from .data import read_rgb_image

# Canonical Ruifrok & Johnston (2001) optical density vectors for H&E staining
_HE_MATRIX = np.array(
    [
        [0.650, 0.704, 0.286],  # Hematoxylin (nuclei, blue-purple)
        [0.072, 0.990, 0.105],  # Eosin (cytoplasm/stroma, pink-red)
        [0.268, 0.570, 0.776],  # Orthogonal residual vector
    ],
    dtype=np.float32,
)
_HE_MATRIX /= np.linalg.norm(_HE_MATRIX, axis=1, keepdims=True)
_HE_INV = np.linalg.inv(_HE_MATRIX).astype(np.float32)

CLASSIC_FEATURE_NAMES = [
    "h_mean", "h_std", "h_q90",
    "e_mean", "e_std", "e_q90",
    "he_ratio",
    "lab_l_mean", "lab_l_std", "lab_l_q10",
    "lab_a_mean", "lab_a_std",
    "lab_b_mean", "lab_b_std",
    "hsv_s_mean", "hsv_s_std",
    "tissue_frac", "bright_frac", "vacuole_count", "vacuole_mean_area",
    "nuc_area_frac", "nuc_count", "nuc_mean_area", "nuc_std_area",
    "nuc_q90_area", "nuc_mean_circ", "nuc_mean_aspect",
    "canny_density", "grad_mag_mean", "fiber_coherence",
]


def deconvolve_he(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Perform Ruifrok-Johnston optical density deconvolution into H and E stain channels."""
    rgb_f = np.clip(rgb.astype(np.float32), 1.0, 255.0) / 255.0
    od = -np.log(rgb_f)
    stains = np.tensordot(od, _HE_INV, axes=([2], [0]))
    h_stain = np.clip(stains[:, :, 0], 0.0, 3.0)
    e_stain = np.clip(stains[:, :, 1], 0.0, 3.0)
    return h_stain, e_stain


def segment_nuclei_classic(
    rgb: np.ndarray,
    postprocess: bool = True,
    min_area: int = 20,
    min_dist: int = 5,
    blur_win: int = 5,
) -> Dict[str, object]:
    """Segment cell nuclei using H-stain deconvolution, Otsu, morphology, and watershed."""
    h_stain, e_stain = deconvolve_he(rgb)
    h_u8 = np.clip((h_stain / 1.5) * 255.0, 0, 255).astype(np.uint8)

    if int(h_u8.max()) - int(h_u8.min()) < 8:
        empty_mask = np.zeros(h_u8.shape, dtype=np.uint8)
        empty_labels = np.zeros(h_u8.shape, dtype=np.int32)
        return {
            "h_stain": h_stain,
            "e_stain": e_stain,
            "h_u8": h_u8,
            "mask": empty_mask,
            "labels": empty_labels,
            "areas": np.array([], dtype=np.float32),
            "circularities": np.array([], dtype=np.float32),
            "aspects": np.array([], dtype=np.float32),
        }

    src = cv2.GaussianBlur(h_u8, (blur_win, blur_win), 0) if postprocess else h_u8
    otsu_thr, mask = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_thr < 28:
        _, mask = cv2.threshold(src, 28, 255, cv2.THRESH_BINARY)

    if not postprocess:
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32) if num_cc > 1 else np.array([], dtype=np.float32)
        widths = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float32) if num_cc > 1 else np.array([], dtype=np.float32)
        heights = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float32) if num_cc > 1 else np.array([], dtype=np.float32)
        aspects = np.maximum(widths, heights) / np.maximum(np.minimum(widths, heights), 1.0)
        circs = np.clip(areas / np.maximum(widths * heights, 1.0), 0.0, 1.0)
        return {
            "h_stain": h_stain,
            "e_stain": e_stain,
            "h_u8": h_u8,
            "mask": mask,
            "labels": labels,
            "areas": areas,
            "circularities": circs,
            "aspects": aspects,
        }

    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se, iterations=1)

    if int(mask_clean.max()) == 0:
        empty_labels = np.zeros(h_u8.shape, dtype=np.int32)
        return {
            "h_stain": h_stain,
            "e_stain": e_stain,
            "h_u8": h_u8,
            "mask": mask_clean,
            "labels": empty_labels,
            "areas": np.array([], dtype=np.float32),
            "circularities": np.array([], dtype=np.float32),
            "aspects": np.array([], dtype=np.float32),
        }

    dist = cv2.distanceTransform(mask_clean, cv2.DIST_L2, 5)
    peak_k = 2 * min_dist + 1
    local_max = (dist == cv2.dilate(dist, np.ones((peak_k, peak_k), np.uint8))) & (dist > 1.5)
    sure_fg = local_max.astype(np.uint8) * 255
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    unknown = cv2.subtract(mask_clean, sure_fg)
    markers[unknown == 255] = 0

    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    guide = cv2.cvtColor(255 - dist_norm, cv2.COLOR_GRAY2BGR)
    ws_labels = cv2.watershed(guide, markers)
    obj_mask = (ws_labels > 1).astype(np.uint8)

    contours, _ = cv2.findContours(obj_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas_list, circs_list, aspects_list = [], [], []
    fg_labels = ws_labels[ws_labels > 1]
    counts = np.bincount(fg_labels)[2:] if fg_labels.size > 0 else np.array([], dtype=np.int64)
    valid_mask = counts >= min_area

    if np.any(valid_mask):
        areas_list = counts[valid_mask].astype(np.float32).tolist()
        for cnt in contours:
            a = cv2.contourArea(cnt)
            if a < min_area:
                continue
            p = cv2.arcLength(cnt, True)
            circ = float(4.0 * np.pi * a / (p * p + 1e-6))
            _, _, bw, bh = cv2.boundingRect(cnt)
            asp = float(max(bw, bh) / max(min(bw, bh), 1))
            circs_list.append(min(circ, 1.0))
            aspects_list.append(min(asp, 10.0))

    return {
        "h_stain": h_stain,
        "e_stain": e_stain,
        "h_u8": h_u8,
        "mask": mask_clean,
        "labels": ws_labels,
        "areas": np.asarray(areas_list, dtype=np.float32),
        "circularities": np.asarray(circs_list, dtype=np.float32),
        "aspects": np.asarray(aspects_list, dtype=np.float32),
    }


def extract_classic_features(
    rgb: np.ndarray,
    postprocess: bool = True,
    min_area: int = 20,
    min_dist: int = 5,
    resize_to: Optional[int] = None,
) -> np.ndarray:
    """Extract 30 interpretable classical CV features (H&E, color, morphology, watershed, edges)."""
    if resize_to is not None and (rgb.shape[0] != resize_to or rgb.shape[1] != resize_to):
        rgb = cv2.resize(rgb, (resize_to, resize_to), interpolation=cv2.INTER_AREA)

    h_img, w_img = rgb.shape[:2]
    total_px = float(h_img * w_img)

    seg = segment_nuclei_classic(rgb, postprocess=postprocess, min_area=min_area, min_dist=min_dist)
    h_stain = seg["h_stain"]
    e_stain = seg["e_stain"]
    nuc_mask = seg["mask"]
    areas = seg["areas"]
    circs = seg["circularities"]
    aspects = seg["aspects"]

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    s_ch = hsv[:, :, 1]

    bright_mask = ((l_ch > 215.0) & (s_ch < 25.0)).astype(np.uint8)
    tissue_frac = 1.0 - float(bright_mask.mean())
    bright_frac = float(bright_mask.mean())

    num_vac, _, vac_stats, _ = cv2.connectedComponentsWithStats(bright_mask, connectivity=4)
    if num_vac > 1:
        vac_areas = vac_stats[1:, cv2.CC_STAT_AREA]
        vac_valid = vac_areas[(vac_areas >= 40) & (vac_areas < 0.85 * total_px)]
        vac_count = float(len(vac_valid))
        vac_mean_area = float(vac_valid.mean() / total_px) if len(vac_valid) > 0 else 0.0
    else:
        vac_count = 0.0
        vac_mean_area = 0.0

    nuc_area_frac = float((nuc_mask > 0).mean())
    nuc_count = float(len(areas))
    if len(areas) > 0:
        nuc_mean_area = float(areas.mean())
        nuc_std_area = float(areas.std())
        nuc_q90_area = float(np.percentile(areas, 90))
    else:
        nuc_mean_area = nuc_std_area = nuc_q90_area = 0.0

    nuc_mean_circ = float(circs.mean()) if len(circs) > 0 else 0.0
    nuc_mean_aspect = float(aspects.mean()) if len(aspects) > 0 else 0.0

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    canny_density = float((edges > 0).mean())

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    grad_mag_mean = float(grad_mag.mean())

    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    trace = jxx + jyy + 1e-6
    diff = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    fiber_coherence = float(diff / trace)

    h_mean = float(h_stain.mean())
    e_mean = float(e_stain.mean())
    he_ratio = float(h_mean / (e_mean + 1e-4))

    feats = np.array(
        [
            h_mean, float(h_stain.std()), float(np.percentile(h_stain, 90)),
            e_mean, float(e_stain.std()), float(np.percentile(e_stain, 90)),
            he_ratio,
            float(l_ch.mean()), float(l_ch.std()), float(np.percentile(l_ch, 10)),
            float(a_ch.mean()), float(a_ch.std()),
            float(b_ch.mean()), float(b_ch.std()),
            float(s_ch.mean()), float(s_ch.std()),
            tissue_frac, bright_frac, vac_count, vac_mean_area,
            nuc_area_frac, nuc_count, nuc_mean_area, nuc_std_area,
            nuc_q90_area, nuc_mean_circ, nuc_mean_aspect,
            canny_density, grad_mag_mean, fiber_coherence,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_classic_batch(
    paths: List[Path],
    postprocess: bool,
    min_area: int,
    min_dist: int,
    resize_to: Optional[int],
) -> np.ndarray:
    """Worker function for joblib chunked parallel extraction."""
    return np.stack(
        [
            extract_classic_features(
                read_rgb_image(p),
                postprocess=postprocess,
                min_area=min_area,
                min_dist=min_dist,
                resize_to=resize_to,
            )
            for p in paths
        ],
        axis=0,
    )


def extract_classic_dataset(
    paths: List[Path],
    postprocess: bool = True,
    min_area: int = 20,
    min_dist: int = 5,
    resize_to: Optional[int] = None,
    n_jobs: int = N_JOBS,
    batch_size: int = 256,
) -> np.ndarray:
    """Parallelized extraction of classical CV descriptors for a list of image paths."""
    chunks = [paths[i : i + batch_size] for i in range(0, len(paths), batch_size)]
    if n_jobs == 1 or len(chunks) <= 1:
        parts = [_extract_classic_batch(ch, postprocess, min_area, min_dist, resize_to) for ch in chunks]
    else:
        parts = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_extract_classic_batch)(ch, postprocess, min_area, min_dist, resize_to)
            for ch in chunks
        )
    return np.vstack(parts).astype(np.float32)


class ClassicPrototypeClassifier:
    """Regularized Mahalanobis / Gaussian Prototype Classifier on classical CV descriptors."""

    def __init__(self, shrinkage: float = 0.25, eps: float = 1e-3, use_priors: bool = False):
        self.shrinkage = shrinkage
        self.eps = eps
        self.use_priors = use_priors
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.centroids_: Optional[np.ndarray] = None
        self.precisions_: Optional[np.ndarray] = None
        self.logdets_: Optional[np.ndarray] = None
        self.log_priors_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicPrototypeClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        Xs = (X - self.mean_) / self.std_

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_feat = Xs.shape[1]

        self.centroids_ = np.zeros((n_classes, n_feat), dtype=np.float64)
        self.precisions_ = np.zeros((n_classes, n_feat, n_feat), dtype=np.float64)
        self.logdets_ = np.zeros(n_classes, dtype=np.float64)
        self.log_priors_ = np.zeros(n_classes, dtype=np.float64)

        for idx, cls in enumerate(self.classes_):
            Xc = Xs[y == cls]
            mu = Xc.mean(axis=0)
            self.centroids_[idx] = mu
            cov = np.cov(Xc, rowvar=False) if len(Xc) > 1 else np.eye(n_feat)
            diag_cov = np.diag(np.diag(cov))
            reg_cov = (1.0 - self.shrinkage) * cov + self.shrinkage * diag_cov + self.eps * np.eye(n_feat)
            sign, logdet = np.linalg.slogdet(reg_cov)
            self.logdets_[idx] = logdet if sign > 0 else 0.0
            self.precisions_[idx] = np.linalg.inv(reg_cov)
            self.log_priors_[idx] = np.log(len(Xc) / len(Xs)) if self.use_priors else 0.0

        return self

    def _log_scores(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        n_samples = Xs.shape[0]
        n_classes = len(self.classes_)
        scores = np.zeros((n_samples, n_classes), dtype=np.float64)
        for idx in range(n_classes):
            diff = Xs - self.centroids_[idx]
            mahal = np.einsum("ij,jk,ik->i", diff, self.precisions_[idx], diff)
            scores[:, idx] = -0.5 * (mahal + self.logdets_[idx]) + self.log_priors_[idx]
        return scores

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self._log_scores(X)
        scores_scaled = scores / np.sqrt(X.shape[1])
        log_probs = scores_scaled - logsumexp(scores_scaled, axis=1, keepdims=True)
        return np.exp(log_probs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self._log_scores(X)
        return self.classes_[np.argmax(scores, axis=1)]


def tune_classic_on_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    shrinkage_grid: Tuple[float, ...] = (0.05, 0.15, 0.30, 0.50, 0.80),
) -> Tuple[ClassicPrototypeClassifier, Dict[str, object]]:
    """Tune shrinkage parameter strictly on validation macro-F1."""
    best_model = None
    best_f1 = -1.0
    best_cfg = {}
    history = []

    for shrink in shrinkage_grid:
        model = ClassicPrototypeClassifier(shrinkage=shrink, eps=1e-3, use_priors=False)
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        history.append({"shrinkage": shrink, "val_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model = model
            best_cfg = {"shrinkage": shrink, "val_macro_f1": val_f1}

    return best_model, {"best": best_cfg, "grid": history}
