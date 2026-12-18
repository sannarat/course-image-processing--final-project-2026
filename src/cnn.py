"""Approach 3: Deep Learning CNN (ResNet18 Transfer Learning) in PyTorch.

Protocol compliance (Section 16.5.3):
- Weight source explicitly specified: torchvision ResNet18_Weights.IMAGENET1K_V1.
- Preprocessing: ImageNet mean/std normalization, deterministic resize when input_size != 224.
- Fine-tuning schedule: full fine-tuning with differential learning rates (backbone 1e-4, head 1e-3),
  AdamW optimizer, CosineAnnealingLR, automatic mixed precision (AMP) on CUDA.
- Best epoch selected STRICTLY by validation macro-F1; test evaluated exactly ONCE.
- GPU timing properly synchronized with torch.cuda.synchronize().
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .config import CLASSES, SEED

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class HistologyDataset(Dataset):
    """PyTorch Dataset for 224x224 H&E RGB patches."""

    def __init__(self, paths: List[Path], labels: np.ndarray, transform=None):
        self.paths = paths
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        if not path.is_file():
            raise FileNotFoundError(f"Файл не найден при чтении в DataLoader: {path}")
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def build_transforms(input_size: int = 224, use_augmentation: bool = True):
    """Build train and eval transforms.

    H&E histology is rotationally & reflectionally invariant, so flips and 90-deg rotations
    are geometrically valid, while mild ColorJitter simulates stain/scanner variations.
    """
    train_ops = []
    if input_size != 224:
        train_ops.append(transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR))

    if use_augmentation:
        train_ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomChoice([
                transforms.RandomRotation((0, 0)),
                transforms.RandomRotation((90, 90)),
                transforms.RandomRotation((180, 180)),
                transforms.RandomRotation((270, 270)),
            ]),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.04),
        ])

    train_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    eval_ops = []
    if input_size != 224:
        eval_ops.append(transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR))
    eval_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def create_resnet18(num_classes: int = len(CLASSES), pretrained: bool = True, freeze_early: bool = False) -> nn.Module:
    """Create ResNet18 classifier with documented ImageNet-1K V1 weights."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    if freeze_early:
        for name, param in model.named_parameters():
            if name.startswith(("conv1", "bn1", "layer1")):
                param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    """Train model for one epoch with optional CUDA AMP."""
    model.train()
    total_loss = 0.0
    total_n = 0
    use_amp = (device.type == "cuda") and (scaler is not None)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(total_n, 1)


@torch.no_grad()
def predict_cnn(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run synchronized inference and return (y_pred, y_proba, elapsed_seconds)."""
    model.eval()
    probs_list = []
    use_amp = device.type == "cuda"

    _sync_device(device)
    t0 = time.perf_counter()

    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(x)
        else:
            logits = model(x)
        probs = F.softmax(logits.float(), dim=1).cpu().numpy()
        probs_list.append(probs)

    _sync_device(device)
    elapsed = time.perf_counter() - t0

    y_proba = np.vstack(probs_list)
    y_pred = np.argmax(y_proba, axis=1)
    return y_pred, y_proba, elapsed


def train_and_evaluate_cnn(
    train_paths: List[Path],
    y_train: np.ndarray,
    val_paths: List[Path],
    y_val: np.ndarray,
    test_paths: Optional[List[Path]] = None,
    y_test: Optional[np.ndarray] = None,
    epochs: int = 10,
    batch_size: int = 64,
    input_size: int = 224,
    use_augmentation: bool = True,
    pretrained: bool = True,
    checkpoint_path: Optional[Path] = None,
    num_workers: Optional[int] = None,
    seed: int = SEED,
) -> Dict[str, object]:
    """Full CNN training loop: select best epoch on val macro-F1, evaluate once on test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if num_workers is None:
        # Dataset/transforms live in this importable module, so spawn workers are safe
        # on Windows too; 0 workers would starve the GPU on TIFF decoding.
        num_workers = min(4, os.cpu_count() or 2)

    train_tf, eval_tf = build_transforms(input_size=input_size, use_augmentation=use_augmentation)
    ds_train = HistologyDataset(train_paths, y_train, transform=train_tf)
    ds_val = HistologyDataset(val_paths, y_val, transform=eval_tf)

    pin = device.type == "cuda"
    persistent = num_workers > 0
    g = torch.Generator()
    g.manual_seed(seed)

    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, persistent_workers=persistent, generator=g)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=persistent)

    model = create_resnet18(num_classes=len(CLASSES), pretrained=pretrained).to(device)

    # Differential learning rates: backbone lower, classification head higher
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if n.startswith("fc.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1e-4, "weight_decay": 1e-4},
            {"params": head_params, "lr": 1e-3, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = []
    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0

    _sync_device(device)
    t_train_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, dl_train, optimizer, device, scaler=scaler)
        scheduler.step()
        val_pred, _, _ = predict_cnn(model, dl_val, device)
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        history.append({"epoch": ep, "train_loss": tr_loss, "val_macro_f1": val_f1})
        print(f"  [ResNet18 | size={input_size} | aug={use_augmentation}] Epoch {ep}/{epochs}: loss={tr_loss:.4f}, val_macro_F1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    _sync_device(device)
    train_time_sec = time.perf_counter() - t_train_start

    # Restore best validation weights before single test evaluation
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_path)

    # Validation predictions of the best-epoch model: ablations are scored on val,
    # so they never touch the test set.
    val_pred, val_proba, val_infer_time_sec = predict_cnn(model, dl_val, device)

    if test_paths is not None and y_test is not None:
        ds_test = HistologyDataset(test_paths, y_test, transform=eval_tf)
        dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
        test_pred, test_proba, infer_time_sec = predict_cnn(model, dl_test, device)
    else:
        test_pred, test_proba, infer_time_sec = None, None, val_infer_time_sec

    return {
        "y_pred": test_pred,
        "y_proba": test_proba,
        "y_pred_val": val_pred,
        "y_proba_val": val_proba,
        "val_infer_time_sec": val_infer_time_sec,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "train_time_sec": train_time_sec,
        "infer_time_sec": infer_time_sec,
        "device": str(device),
    }
