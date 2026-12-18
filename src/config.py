"""Centralized configuration, constants, and reproducibility utilities."""

import importlib
import os
import platform
import random
from pathlib import Path
from typing import Dict

import numpy as np

try:
    import torch
except ImportError:
    torch = None

SEED: int = 42

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
ARTIFACTS_DIR: Path = ROOT_DIR / "artifacts"

# Official Zenodo Record 1214456 (Kather, Halama, Marx, 2018; CC BY 4.0)
ZENODO_URLS: Dict[str, str] = {
    "NCT-CRC-HE-100K": "https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip?download=1",
    "CRC-VAL-HE-7K": "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip?download=1",
}

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

CLASS_DESCRIPTIONS = {
    "ADI": "Жировая ткань (Adipose)",
    "BACK": "Фон стекла (Background)",
    "DEB": "Детрит / некроз (Debris)",
    "LYM": "Лимфоциты (Lymphocytes)",
    "MUC": "Слизь (Mucus)",
    "MUS": "Гладкая мускулатура (Smooth muscle)",
    "NORM": "Нормальная слизистая (Normal colon mucosa)",
    "STR": "Строма опухоли (Cancer-associated stroma)",
    "TUM": "Аденокарцинома (Colorectal adenocarcinoma epithelium)",
}

# Execution presets:
# - "full": all 100,000 train+val patches (NCT-CRC-HE-100K) + all 7,180 independent test patches (CRC-VAL-HE-7K)
# - "balanced_fast": 2,000 patches/class train+val (18,000 total) + all 7,180 independent test patches
# - "dev": 250 patches/class train+val (2,250 total) + 900 test patches for fast verification on any laptop
MODE_PRESETS = {
    "full": {
        "max_per_class_trainval": None,
        "max_per_class_test": None,
        "val_ratio": 0.15,
        "cnn_epochs": 10,
        "cnn_batch_size": 64,
        "ablation_max_per_class": 1500,
        "ablation_cnn_epochs": 5,
        "bootstrap_n": 1000,
    },
    "balanced_fast": {
        "max_per_class_trainval": 2000,
        "max_per_class_test": None,
        "val_ratio": 0.15,
        "cnn_epochs": 8,
        "cnn_batch_size": 64,
        "ablation_max_per_class": 1000,
        "ablation_cnn_epochs": 4,
        "bootstrap_n": 1000,
    },
    "dev": {
        "max_per_class_trainval": 250,
        "max_per_class_test": 100,
        "val_ratio": 0.20,
        "cnn_epochs": 3,
        "cnn_batch_size": 64,
        "ablation_max_per_class": 150,
        "ablation_cnn_epochs": 2,
        "bootstrap_n": 300,
    },
}

# Final run target: RTX 4060 Laptop (8 GB VRAM) -> balanced_fast, batch 64
DEFAULT_MODE = os.environ.get("CW_MODE", "balanced_fast")
N_JOBS = int(os.environ.get("CW_N_JOBS", "-1"))

REQUIRED_VERSIONS = {
    "numpy": "1.26",
    "scipy": "1.11",
    "cv2": "4.9",
    "skimage": "0.22",
    "sklearn": "1.4",
    "torch": "2.2",
}


def set_global_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_hardware_info() -> Dict[str, str]:
    """Return CPU/GPU hardware specifications for protocol reporting."""
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": str(os.cpu_count()),
        "gpu": "CPU only",
    }
    if torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = f"{props.name} ({props.total_memory / (1024**3):.1f} GB VRAM)"
    return info


def check_env() -> Dict[str, str]:
    """Check minimum required library versions and print environment summary."""
    hw = get_hardware_info()
    print(f"Python: {hw['python']} | OS: {hw['os']} | CPU cores: {hw['cpu_cores']} | GPU: {hw['gpu']}")
    results = {}
    for mod_name, min_ver in REQUIRED_VERSIONS.items():
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "0.0")
            need = tuple(map(int, min_ver.split(".")))
            have_parts = []
            for p in ver.split(".")[:2]:
                digits = "".join(ch for ch in p if ch.isdigit())
                have_parts.append(int(digits) if digits else 0)
            have = tuple(have_parts)
            status = "OK" if have >= need else f"ниже требуемой ({min_ver})"
            print(f"  {mod_name:10s} {ver:12s} [{status}]")
            results[mod_name] = ver
        except ImportError:
            print(f"  {mod_name:10s} {'MISSING':12s} [НЕ УСТАНОВЛЕН]")
            results[mod_name] = "MISSING"
    return results
