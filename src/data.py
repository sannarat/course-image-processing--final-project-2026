"""Data downloading, verification, strict group-disjoint splitting, and I/O."""

import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from .config import (
    ARTIFACTS_DIR,
    CLASS_TO_IDX,
    CLASSES,
    DATA_DIR,
    MODE_PRESETS,
    ROOT_DIR,
    SEED,
    ZENODO_URLS,
)


def read_rgb_image(path: Path) -> np.ndarray:
    """Read an image strictly in RGB uint8 format; raise ValueError on failure."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Изображение не найдено: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Ошибка чтения изображения (повреждённый файл): {path}")
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Некорректное число каналов {bgr.shape} в файле: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _find_dataset_root(base_dir: Path, expected_name: str) -> Optional[Path]:
    """Locate folder containing the 9 NCT-CRC class subdirectories."""
    candidates = [
        base_dir / expected_name,
        base_dir / expected_name / expected_name,
        base_dir,
    ]
    for cand in candidates:
        if cand.is_dir() and all((cand / cls).is_dir() for cls in CLASSES):
            return cand
    if base_dir.is_dir():
        for sub in base_dir.iterdir():
            if sub.is_dir() and all((sub / cls).is_dir() for cls in CLASSES):
                if expected_name.lower() in sub.name.lower() or expected_name == "NCT-CRC-HE-100K":
                    return sub
    return None


def _download_with_progress(url: str, dest: Path) -> None:
    """Download a file from URL with a tqdm progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Coursework-Var3-Downloader/1.0"})
    with urllib.request.urlopen(req) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=f"Downloading {dest.name}"
        ) as pbar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))


def ensure_datasets(data_dir: Path = DATA_DIR, auto_download: bool = False) -> Tuple[Path, Optional[Path]]:
    """Verify presence of NCT-CRC-HE-100K (and optional independent CRC-VAL-HE-7K)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    trainval_root = _find_dataset_root(data_dir, "NCT-CRC-HE-100K")
    test_root = _find_dataset_root(data_dir, "CRC-VAL-HE-7K")

    if auto_download:
        for name, current in [("NCT-CRC-HE-100K", trainval_root), ("CRC-VAL-HE-7K", test_root)]:
            if current is None:
                zip_path = data_dir / f"{name}.zip"
                if not zip_path.exists():
                    print(f"Скачивание {name} с Zenodo (DOI: 10.5281/zenodo.1214456)...")
                    _download_with_progress(ZENODO_URLS[name], zip_path)
                print(f"Распаковка {zip_path.name} в {data_dir}...")
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(data_dir)
                zip_path.unlink(missing_ok=True)

        trainval_root = _find_dataset_root(data_dir, "NCT-CRC-HE-100K")
        test_root = _find_dataset_root(data_dir, "CRC-VAL-HE-7K")

    if trainval_root is None:
        raise FileNotFoundError(
            f"Датасет NCT-CRC-HE-100K не найден в {data_dir}.\n"
            f"Скачайте NCT-CRC-HE-100K.zip и CRC-VAL-HE-7K.zip с https://zenodo.org/records/1214456\n"
            f"и распакуйте в ./data/NCT-CRC-HE-100K и ./data/CRC-VAL-HE-7K "
            f"(либо запустите ensure_datasets(auto_download=True))."
        )

    return trainval_root, test_root


def _scan_cohort(root: Path, cohort_name: str) -> pd.DataFrame:
    """Scan all 9 class directories and build a deterministic manifest DataFrame."""
    records = []
    valid_exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    for cls_name in CLASSES:
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Отсутствует папка класса {cls_name} в {root}")
        files = sorted([p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts])
        for fp in files:
            try:
                rel_path = fp.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
            except ValueError:
                rel_path = fp.as_posix()
            records.append(
                {
                    "path": rel_path,
                    "filename": fp.name,
                    "class_name": cls_name,
                    "label": CLASS_TO_IDX[cls_name],
                    "cohort": cohort_name,
                    "group_id": f"{cohort_name}",
                }
            )
    return pd.DataFrame(records)


def _stratified_subsample(df: pd.DataFrame, max_per_class: Optional[int], seed: int) -> pd.DataFrame:
    """Deterministically subsample up to max_per_class patches per class."""
    if max_per_class is None:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = []
    for cls_idx in range(len(CLASSES)):
        sub = df[df["label"] == cls_idx]
        if len(sub) > max_per_class:
            chosen = rng.choice(sub.index.to_numpy(), size=max_per_class, replace=False)
            chosen.sort()
            parts.append(df.loc[chosen])
        else:
            parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def check_disjoint(train_items, test_items, name: str = "split") -> Tuple[int, int]:
    """Assert zero overlap between two sets of paths or group identifiers."""
    a, b = set(train_items), set(test_items)
    inter = a & b
    assert not inter, f"{name}: обнаружено пересечение ({len(inter)}): {sorted(list(inter))[:5]}"
    return len(a), len(b)


def prepare_splits(
    mode: str = "full",
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    auto_download: bool = False,
    seed: int = SEED,
    force_rebuild: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Build or load reproducible train / val / test splits."""
    if mode not in MODE_PRESETS:
        raise ValueError(f"Неизвестный режим '{mode}'. Доступны: {list(MODE_PRESETS.keys())}")

    preset = MODE_PRESETS[mode]
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    split_file = artifacts_dir / f"splits_{mode}.json"

    if split_file.exists() and not force_rebuild:
        with open(split_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        splits = {k: pd.DataFrame(v) for k, v in payload["splits"].items()}
        first_path = ROOT_DIR / splits["train"].iloc[0]["path"]
        if first_path.exists():
            check_disjoint(splits["train"]["path"], splits["val"]["path"], "train vs val paths")
            check_disjoint(splits["train"]["path"], splits["test"]["path"], "train vs test paths")
            check_disjoint(splits["val"]["path"], splits["test"]["path"], "val vs test paths")
            return splits

    trainval_root, test_root = ensure_datasets(data_dir=data_dir, auto_download=auto_download)
    df_100k = _scan_cohort(trainval_root, cohort_name="NCT-CRC-HE-100K")
    df_100k = _stratified_subsample(df_100k, preset["max_per_class_trainval"], seed=seed)

    if test_root is not None:
        df_7k = _scan_cohort(test_root, cohort_name="CRC-VAL-HE-7K")
        df_test = _stratified_subsample(df_7k, preset["max_per_class_test"], seed=seed + 1)

        sss = StratifiedShuffleSplit(n_splits=1, test_size=preset["val_ratio"], random_state=seed)
        tr_idx, va_idx = next(sss.split(df_100k, df_100k["label"]))
        df_train = df_100k.iloc[tr_idx].reset_index(drop=True)
        df_val = df_100k.iloc[va_idx].reset_index(drop=True)
        external_test = True
    else:
        print(
            "[WARNING] CRC-VAL-HE-7K не найден — используется внутреннее разбиение NCT-CRC-HE-100K "
            "(70/15/15). Для строгой пациент-независимой оценки рекомендуется добавить CRC-VAL-HE-7K."
        )
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, tmp_idx = next(sss1.split(df_100k, df_100k["label"]))
        df_train = df_100k.iloc[tr_idx].reset_index(drop=True)
        df_tmp = df_100k.iloc[tmp_idx].reset_index(drop=True)

        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
        va_idx, te_idx = next(sss2.split(df_tmp, df_tmp["label"]))
        df_val = df_tmp.iloc[va_idx].reset_index(drop=True)
        df_test = df_tmp.iloc[te_idx].reset_index(drop=True)
        external_test = False

    check_disjoint(df_train["path"], df_val["path"], "train vs val paths")
    check_disjoint(df_train["path"], df_test["path"], "train vs test paths")
    check_disjoint(df_val["path"], df_test["path"], "val vs test paths")
    if external_test:
        check_disjoint(df_train["cohort"], df_test["cohort"], "train vs test patient cohorts")
        check_disjoint(df_val["cohort"], df_test["cohort"], "val vs test patient cohorts")

    splits = {"train": df_train, "val": df_val, "test": df_test}
    payload = {
        "mode": mode,
        "seed": seed,
        "external_patient_disjoint_test": external_test,
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": {k: v.to_dict(orient="records") for k, v in splits.items()},
    }
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return splits


def resolve_paths(df: pd.DataFrame) -> List[Path]:
    """Convert relative manifest paths to concrete Path objects."""
    out = []
    for p in df["path"].tolist():
        fp = Path(p)
        out.append(fp if fp.is_absolute() else (ROOT_DIR / fp))
    return out


def verify_dataset_integrity(splits: Dict[str, pd.DataFrame], sample_check: int = 200) -> Dict[str, object]:
    """Verify readability, dimensions, dtype, and value range across splits."""
    rng = np.random.default_rng(SEED)
    checked = 0
    shapes = set()
    dtypes = set()
    min_val, max_val = 255, 0

    for split_name, df in splits.items():
        paths = resolve_paths(df)
        n = min(sample_check, len(paths))
        idxs = rng.choice(len(paths), size=n, replace=False)
        for idx in idxs:
            img = read_rgb_image(paths[idx])
            shapes.add(img.shape)
            dtypes.add(str(img.dtype))
            min_val = min(min_val, int(img.min()))
            max_val = max(max_val, int(img.max()))
            assert not np.isnan(img).any(), f"NaN обнаружен в {paths[idx]}"
            checked += 1

    assert shapes == {(224, 224, 3)}, f"Неожиданные размеры изображений: {shapes}"
    assert dtypes == {"uint8"}, f"Неожиданный тип данных: {dtypes}"
    assert 0 <= min_val and max_val <= 255, f"Выход за диапазон [0, 255]: [{min_val}, {max_val}]"

    return {
        "checked_images": checked,
        "shapes": list(shapes),
        "dtypes": list(dtypes),
        "value_range": (min_val, max_val),
    }
