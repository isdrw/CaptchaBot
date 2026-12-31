#!/usr/bin/env python3
"""
Advanced CAPTCHA Image Classification Training & Ensembling Script.
Includes: stratified split, aspect-preserving resize / native-res option,
multi-backbone support (torchvision + OpenCLIP / SigLIP), two-stage fine-tuning,
differential LR, AMP (bf16/fp16/fp32), gradient clipping, Mixup, label smoothing,
class weighting, val logits saving, TTA hflip, bias tuning, run metadata logging,
--eval-only, and --ensemble-only mode.
"""

import argparse
import copy
import json
import os
import random

import numpy as np
import timm
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

try:
    import open_clip
except ImportError:
    open_clip = None


def _is_clip_arch(arch: str) -> bool:
    return arch.startswith("clip:")


def _is_head_param(name: str) -> bool:
    return name.startswith(("fc.", "classifier.", "head.", "heads.", "clip_head."))


class ClipClassifier(nn.Module):
    def __init__(self, model_name: str, pretrained: str, num_classes: int):
        super().__init__()
        if open_clip is None:
            raise RuntimeError(
                "CLIP/SigLIP support requires open-clip-torch (`pip install open-clip-torch`)."
            )
        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.visual = clip_model.visual
        embed_dim = getattr(clip_model, "embed_dim", None)
        if embed_dim is None:
            embed_dim = clip_model.visual.output_dim
        self.clip_head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.visual(x)
        if isinstance(feats, tuple):
            feats = feats[0]
        return self.clip_head(feats.float())


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "--device cuda was requested, but torch.cuda.is_available() is False. "
                "Verify your CUDA PyTorch wheel and NVIDIA driver."
            )
        return torch.device("cuda")
    return torch.device(device_arg)


def _resolve_amp(device: torch.device, amp_dtype: str):
    if device.type != "cuda" or amp_dtype == "fp32":
        return False, torch.float32, False
    if amp_dtype == "bf16" and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False  # No GradScaler needed for bf16
    return True, torch.float16, True


def parse_args():
    parser = argparse.ArgumentParser(description="CAPTCHA Trainer & Ensembler")
    parser.add_argument("--data-dir", type=str, default="data/train_val/train_val_data")
    parser.add_argument("--test-dir", type=str, default="data/test/test_data/test")
    parser.add_argument("--output-dir", type=str, default="prediction")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (default: <output-dir>/best_model.pth)",
    )
    parser.add_argument(
        "--save-checkpoint",
        action="store_true",
        default=False,
        help="Write best_model.pth to disk (disabled by default to avoid large repo files)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run evaluation only without training",
    )
    parser.add_argument(
        "--ensemble-only",
        action="store_true",
        default=False,
        help="Blend saved val_logits.npz and captcha_predictions.csv from --ensemble-dirs",
    )
    parser.add_argument(
        "--ensemble-dirs",
        nargs="+",
        default=None,
        help="List of run directories containing val_logits.npz and captcha_predictions.csv",
    )
    parser.add_argument(
        "--ensemble-weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional explicit weights matching --ensemble-dirs",
    )
    parser.add_argument(
        "--ensemble-mode",
        type=str,
        choices=["uniform", "val_acc", "val_f1"],
        default="val_acc",
        help="Automatic weighting scheme when --ensemble-weights is not provided",
    )
    parser.add_argument(
        "--ensemble-temp-scale",
        action="store_true",
        default=False,
        help="Fit per-model temperature scaling on val_logits.npz before blending",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        help=(
            "Model arch: scratch, resnet18, resnet34, resnet50, convnext_tiny, "
            "convnext_base, convnext_large, densenet201, swin_b, efficientnet_b2, "
            "vit_b_16, or clip:<arch>:<pretrained> (e.g. clip:ViT-L-14-336:openai)"
        ),
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Target size when not using --native-res (e.g. 224, 288, 336, 384)",
    )
    parser.add_argument(
        "--native-res",
        action="store_true",
        default=False,
        help="Keep original image dimensions without resizing (use --batch-size 1 if sizes vary)",
    )
    parser.add_argument(
        "--resize-mode",
        type=str,
        choices=["pad", "stretch", "shortest"],
        default="pad",
        help="How to resize to --img-size: pad (letterbox), stretch, or shortest-edge",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3, help="Classifier LR")
    parser.add_argument(
        "--backbone-lr", type=float, default=1e-4, help="Backbone LR after unfreeze"
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Max gradient norm for clipping (0.0=disabled)",
    )
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=["plateau", "cosine"],
        default="plateau",
        help="LR schedule for Phase 2 (plateau or cosine)",
    )
    parser.add_argument(
        "--freeze-epochs", type=int, default=2, help="Epochs to train only head"
    )
    parser.add_argument(
        "--unfreeze-layer3",
        action="store_true",
        help="Also unfreeze earlier backbone stage",
    )
    parser.add_argument(
        "--unfreeze-all",
        action="store_true",
        help="Unfreeze the entire backbone in Phase 2",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, choices=["auto", "cuda", "cpu"], default="auto"
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        choices=["fp16", "bf16", "fp32"],
        default="bf16",
        help="CUDA autocast precision (bf16 recommended for CLIP/ViT to avoid FP16 collapse)",
    )
    parser.add_argument(
        "--tta-hflip",
        action="store_true",
        default=False,
        help="Test-time augmentation with horizontal flip averaging on test set",
    )
    parser.add_argument(
        "--val-tta-hflip",
        action="store_true",
        default=False,
        help="Also use horizontal-flip TTA during validation",
    )
    parser.add_argument(
        "--weight-power",
        type=float,
        default=0.5,
        help="Class weight power: 0.0=none, 0.5=sqrt(inv), 1.0=inverse",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Label smoothing epsilon for CrossEntropyLoss (0.0=none)",
    )
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.0,
        help="Mixup Beta alpha (>0 enables Mixup during training)",
    )
    parser.add_argument(
        "--mixup-stop-frac",
        type=float,
        default=0.85,
        help="Stop Mixup after this fraction of total epochs",
    )
    parser.add_argument(
        "--random-erasing",
        type=float,
        default=0.0,
        help="Probability of RandomErasing on training tensors (0.0=off)",
    )
    parser.add_argument(
        "--logit-bias-json",
        type=str,
        default=None,
        help="Path to JSON with per-class logit bias adjustments (applied to test preds)",
    )
    parser.add_argument(
        "--tune-other-bias",
        action="store_true",
        help="Grid-search Other-class bias offset and write logit-bias JSON",
    )
    return parser.parse_args()


class LetterboxPad:
    """Resize preserving aspect ratio and pad to (size, size)."""

    def __init__(self, size: int, fill=(0, 0, 0)):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == 0 or h == 0:
            return img.resize((self.size, self.size))
        scale = self.size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        pad_left = (self.size - new_w) // 2
        pad_top = (self.size - new_h) // 2
        pad_right = self.size - new_w - pad_left
        pad_bottom = self.size - new_h - pad_top
        return ImageOps.expand(
            resized, border=(pad_left, pad_top, pad_right, pad_bottom), fill=self.fill
        )


class TestImageDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.folder = folder
        self.transform = transform
        self.img_names = sorted(f for f in os.listdir(folder) if f.endswith(".png"))

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.folder, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, img_name


def build_transforms(args):
    train_ops = []
    val_ops = []

    if "siglip" in args.model.lower():
        norm_mean = [0.5, 0.5, 0.5]
        norm_std = [0.5, 0.5, 0.5]
    elif _is_clip_arch(args.model):
        norm_mean = [0.48145466, 0.4578275, 0.40821073]
        norm_std = [0.26862954, 0.26130258, 0.27577711]
    else:
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]

    if not args.native_res:
        if args.resize_mode == "pad":
            train_ops.append(LetterboxPad(args.img_size))
            val_ops.append(LetterboxPad(args.img_size))
        elif args.resize_mode == "shortest":
            train_ops.append(transforms.Resize(args.img_size))
            val_ops.append(transforms.Resize(args.img_size))
        else:
            train_ops.append(transforms.Resize((args.img_size, args.img_size)))
            val_ops.append(transforms.Resize((args.img_size, args.img_size)))

    train_ops.extend([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    if args.random_erasing > 0.0:
        train_ops.append(transforms.RandomErasing(p=args.random_erasing, scale=(0.02, 0.15)))

    val_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    return transforms.Compose(train_ops), transforms.Compose(val_ops)


def load_data(args, device: torch.device):
    set_seed(args.seed)
    train_transform, val_transform = build_transforms(args)

    full_dataset = datasets.ImageFolder(args.data_dir)
    class_names = full_dataset.classes
    num_classes = len(class_names)
    assert num_classes == 12, f"Expected 12 classes, got {num_classes}"

    if args.native_res and args.batch_size > 1:
        print("Warning: --native-res with --batch-size > 1 can fail if images have different sizes.")

    targets = [label for _, label in full_dataset.samples]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train_idx, valid_idx = next(sss.split(range(len(full_dataset)), targets))

    train_dataset = Subset(datasets.ImageFolder(args.data_dir, transform=train_transform), train_idx)
    valid_dataset = Subset(datasets.ImageFolder(args.data_dir, transform=val_transform), valid_idx)

    all_train_targets = [targets[i] for i in train_idx]
    class_counts = np.bincount(all_train_targets, minlength=num_classes)
    print("=== Training Set Class Distribution ===")
    for i, cls in enumerate(class_names):
        count = int(class_counts[i])
        pct = 100.0 * count / len(all_train_targets) if all_train_targets else 0.0
        print(f"  {cls:12s}: {count:4d} images ({pct:5.1f}%)")
    print(f"  Total training images: {len(all_train_targets)}")

    power = args.weight_power
    if power == 0.0:
        weights = np.ones(num_classes, dtype=np.float64)
        print("=> No class weighting (weight-power=0.0)")
    else:
        weights = 1.0 / (np.clip(class_counts, 1, None) ** power)
        weights = weights / weights.sum() * num_classes
        print(f"=> Power class weights (weight-power={power})")

    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    test_dataset = TestImageDataset(args.test_dir, transform=val_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    return {
        "train_loader": train_loader,
        "valid_loader": valid_loader,
        "test_loader": test_loader,
        "num_classes": num_classes,
        "class_names": class_names,
        "weight_tensor": weight_tensor,
    }


def _scratch_cnn(num_classes: int) -> nn.Module:
    model = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
        nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1),
        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.MaxPool2d(2, stride=2),
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(256, num_classes),
    )
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.001)
    return model


def build_model(args, num_classes: int) -> nn.Module:
    arch = args.model
    if arch == "scratch":
        print("=> Building scratch CNN...")
        return _scratch_cnn(num_classes)

    if _is_clip_arch(arch):
        parts = arch.split(":", 2)
        if len(parts) != 3:
            raise ValueError(
                "Use format clip:<arch>:<pretrained>, e.g. clip:ViT-L-14-336:openai"
            )
        _, clip_arch, pretrained = parts
        print(f"=> Building OpenCLIP {clip_arch} ({pretrained})...")
        model = ClipClassifier(clip_arch, pretrained, num_classes)
        for name, param in model.named_parameters():
            param.requires_grad = _is_head_param(name)
        return model

    print(f"=> Building {arch} with pretrained weights...")
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet34":
        model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif arch == "convnext_base":
        model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif arch == "convnext_large":
        model = models.convnext_large(weights=models.ConvNeXt_Large_Weights.DEFAULT)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif arch == "densenet201":
        model = models.densenet201(weights=models.DenseNet201_Weights.DEFAULT)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif arch == "swin_b":
        model = models.swin_b(weights=models.Swin_B_Weights.DEFAULT)
        model.head = nn.Linear(model.head.in_features, num_classes)
    elif arch == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    elif arch == "efficientnet_b2":
        model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif arch == "eva02_base_patch14_448.mim_in22k_ft_in1k":
        model = timm.create_model("eva02_base_patch14_448.mim_in22k_ft_in1k", pretrained=True, num_classes=num_classes)
        print(f"=> Building eva02_base_patch14_448 (IMAGENET1K+IN1K)...")
    else:
        raise ValueError(f"Unsupported model architecture: {arch}")

    for name, param in model.named_parameters():
        param.requires_grad = _is_head_param(name)
    return model


def set_backbone_trainable(
    model: nn.Module,
    freeze_backbone: bool,
    unfreeze_earlier: bool,
    unfreeze_all: bool = False,
):
    for name, param in model.named_parameters():
        if _is_head_param(name):
            param.requires_grad = True
        elif freeze_backbone:
            param.requires_grad = False
        elif unfreeze_all:
            param.requires_grad = True
        elif (
            "layer4" in name
            or "features.7" in name
            or "features.8" in name
            or (
                unfreeze_earlier
                and (
                    "layer3" in name
                    or "layer2" in name
                    or "features.6" in name
                    or "features.5" in name
                    or "features.4" in name
                )
            )
        ):
            param.requires_grad = True


def build_optimizer(model: nn.Module, args, phase2: bool):
    if not phase2:
        trainable = [p for p in model.parameters() if p.requires_grad]
        return optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    head_params, decay_params, no_decay_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_head_param(name):
            head_params.append(param)
        elif "bn" in name or "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return optim.AdamW([
        {"params": head_params, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": decay_params, "lr": args.backbone_lr, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "lr": args.backbone_lr, "weight_decay": 0.0},
    ])


def make_scheduler(optimizer, args, remaining_epochs: int):
    if args.scheduler == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, remaining_epochs), eta_min=args.backbone_lr * 0.05
        )
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(1, args.patience // 2)
    )


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    scaler,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    mixup_alpha: float = 0.0,
    grad_clip: float = 1.0,
):
    model.train()
    losses = AverageMeter()
    correct = 0
    total = 0
    non_blocking = device.type == "cuda"

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        optimizer.zero_grad()

        use_mixup = mixup_alpha > 0.0 and inputs.size(0) > 1
        if use_mixup:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(inputs.size(0), device=device)
            mixed_inputs = lam * inputs + (1.0 - lam) * inputs[perm]
            labels_a, labels_b = labels, labels[perm]
        else:
            mixed_inputs = inputs

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs = model(mixed_inputs)
            if use_mixup:
                loss = lam * criterion(outputs, labels_a) + (1.0 - lam) * criterion(outputs, labels_b)
            else:
                loss = criterion(outputs, labels)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        losses.update(loss.item(), inputs.size(0))
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return losses.avg, correct / total


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    class_names,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    save_path=None,
    tta_hflip: bool = False,
):
    model.eval()
    losses = AverageMeter()
    correct = 0
    total = 0
    all_preds, all_targets, all_logits = [], [], []
    non_blocking = device.type == "cuda"

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if tta_hflip:
                outputs = 0.5 * (outputs + model(inputs.flip(3)))

        losses.update(loss.item(), inputs.size(0))
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
        all_logits.extend(outputs.float().cpu().numpy())

    avg_loss = losses.avg
    avg_acc = correct / total
    target_labels = list(range(len(class_names)))
    avg_f1 = (
        f1_score(all_targets, all_preds, average="macro", zero_division=0)
        if len(set(all_targets)) > 1
        else 0.0
    )
    report = classification_report(
        all_targets, all_preds, labels=target_labels, target_names=class_names, zero_division=0
    )
    cm = (
        confusion_matrix(all_targets, all_preds, labels=target_labels)
        if all_targets
        else np.array([[0]])
    )

    if save_path is not None:
        np.savez(
            save_path,
            logits=np.asarray(all_logits, dtype=np.float32),
            targets=np.asarray(all_targets),
            class_names=np.asarray(class_names),
        )
        print(f"=> Saved validation logits to {save_path}")

    return avg_loss, avg_acc, avg_f1, report, cm


def apply_logit_bias(logits: np.ndarray, bias_json: str, class_names: list[str]) -> np.ndarray:
    if not bias_json or bias_json == "null":
        # No logit bias adjustment requested
        return logits
    with open(bias_json, "r") as f:
        bias_dict = json.load(f)
    bias_array = np.array([float(bias_dict.get(cls, 0.0)) for cls in class_names], dtype=np.float64)
    return logits + bias_array


def tune_other_bias(val_logits_path: str, class_names: list[str], output_json_path: str) -> float:
    data = np.load(val_logits_path)
    logits = data["logits"]
    targets = data["targets"]
    other_idx = class_names.index("Other")

    biases = np.arange(-0.5, 2.75, 0.25)
    best_acc = -1.0
    best_bias = float(biases[0])

    print("=== Tuning Other-class bias offset ===")
    for bias in biases:
        adj = logits.copy()
        adj[:, other_idx] += bias
        preds = np.argmax(adj, axis=1)
        acc = float(np.mean(preds == targets))
        print(f"  Bias {bias:+.2f}: accuracy = {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_bias = float(bias)

    bias_dict = {"Other": best_bias}
    with open(output_json_path, "w") as f:
        json.dump(bias_dict, f, indent=2)
    print(f"=> Best Other bias: {best_bias:+.2f} (val acc={best_acc:.4f}) -> {output_json_path}")
    return best_bias


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit scalar temperature T > 0 to minimize validation NLL."""
    logits_t = torch.tensor(logits, dtype=torch.float64)
    targets_t = torch.tensor(targets, dtype=torch.long)
    log_temp = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = criterion(logits_t / temp, targets_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())


def run_ensemble(args, output_dir: str):
    if not args.ensemble_dirs or len(args.ensemble_dirs) < 2:
        raise ValueError("--ensemble-only requires at least 2 directories in --ensemble-dirs.")

    val_logits_list = []
    test_logits_list = []
    ref_targets = None
    ref_classes = None
    ref_files = None
    per_run_stats = []

    for run_dir in args.ensemble_dirs:
        val_path = os.path.join(run_dir, "val_logits.npz")
        csv_path = os.path.join(run_dir, "captcha_predictions.csv")
        if not os.path.exists(val_path):
            raise FileNotFoundError(f"Missing val_logits.npz in {run_dir}")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing captcha_predictions.csv in {run_dir}")

        val_data = np.load(val_path)
        v_logits = val_data["logits"].astype(np.float64)
        v_targets = val_data["targets"]
        v_classes = [str(c) for c in val_data["class_names"]]

        if ref_classes is None:
            ref_classes = v_classes
            ref_targets = v_targets
        else:
            if v_classes != ref_classes:
                raise ValueError(f"Class name mismatch in {run_dir}: {v_classes} vs {ref_classes}")
            if not np.array_equal(v_targets, ref_targets):
                raise ValueError(f"Validation target mismatch in {run_dir}")

        df = pd.read_csv(csv_path)
        if "ImageName" not in df.columns:
            raise ValueError(f"Missing ImageName column in {csv_path}")
        missing_cols = [c for c in ref_classes if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing class columns in {csv_path}: {missing_cols}")

        files = df["ImageName"].astype(str).tolist()
        t_logits = df[ref_classes].to_numpy(dtype=np.float64)

        if ref_files is None:
            ref_files = files
        elif files != ref_files:
            df_aligned = df.set_index("ImageName").loc[ref_files]
            t_logits = df_aligned[ref_classes].to_numpy(dtype=np.float64)

        temp = 1.0
        if args.ensemble_temp_scale:
            temp = fit_temperature(v_logits, v_targets)
            v_logits = v_logits / temp
            t_logits = t_logits / temp

        v_preds = np.argmax(v_logits, axis=1)
        v_acc = float(np.mean(v_preds == v_targets))
        v_f1 = float(f1_score(v_targets, v_preds, average="macro", zero_division=0))

        per_run_stats.append({
            "run_dir": run_dir,
            "val_acc": v_acc,
            "val_macro_f1": v_f1,
            "temperature": temp,
        })
        print(f"  [{run_dir}] val_acc={v_acc:.4f} | val_macro_f1={v_f1:.4f} | temp={temp:.3f}")

        val_logits_list.append(v_logits)
        test_logits_list.append(t_logits)

    if args.ensemble_weights is not None:
        if len(args.ensemble_weights) != len(args.ensemble_dirs):
            raise ValueError("--ensemble-weights must match length of --ensemble-dirs")
        weights = np.asarray(args.ensemble_weights, dtype=np.float64)
    elif args.ensemble_mode == "val_f1":
        weights = np.asarray([s["val_macro_f1"] for s in per_run_stats], dtype=np.float64)
    elif args.ensemble_mode == "val_acc":
        weights = np.asarray([s["val_acc"] for s in per_run_stats], dtype=np.float64)
    else:
        weights = np.ones(len(args.ensemble_dirs), dtype=np.float64)

    weights = np.clip(weights, 0.0, None)
    if weights.sum() <= 0:
        weights = np.ones(len(args.ensemble_dirs), dtype=np.float64)
    weights = weights / weights.sum()

    print("=> Ensemble weights:", {d: round(float(w), 4) for d, w in zip(args.ensemble_dirs, weights)})

    blended_val = sum(w * vl for w, vl in zip(weights, val_logits_list))
    blended_test = sum(w * tl for w, tl in zip(weights, test_logits_list))

    val_logits_out = os.path.join(output_dir, "val_logits.npz")
    np.savez(
        val_logits_out,
        logits=blended_val.astype(np.float32),
        targets=np.asarray(ref_targets),
        class_names=np.asarray(ref_classes),
    )

    val_preds = np.argmax(blended_val, axis=1)
    ens_acc = float(np.mean(val_preds == ref_targets))
    ens_f1 = float(f1_score(ref_targets, val_preds, average="macro", zero_division=0))
    print(f"\nEnsemble ValAcc={ens_acc:.4f} | Ensemble ValMacroF1={ens_f1:.4f}")
    print(
        classification_report(
            ref_targets,
            val_preds,
            labels=list(range(len(ref_classes))),
            target_names=ref_classes,
            zero_division=0,
        )
    )

    if args.tune_other_bias:
        bias_json_out = os.path.join(output_dir, "logit_bias_other.json")
        tune_other_bias(val_logits_out, ref_classes, bias_json_out)

    if args.logit_bias_json is not None:
        print(f"=> Applying logit bias from {args.logit_bias_json}")
        blended_test = apply_logit_bias(blended_test, args.logit_bias_json, ref_classes)

    save_predictions_csv(ref_files, blended_test, ref_classes, output_dir)

    summary = {
        "mode": args.ensemble_mode,
        "temp_scaling": args.ensemble_temp_scale,
        "weights": {d: float(w) for d, w in zip(args.ensemble_dirs, weights)},
        "ensemble_val_acc": ens_acc,
        "ensemble_val_macro_f1": ens_f1,
        "runs": per_run_stats,
    }
    summary_path = os.path.join(output_dir, "ensemble_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=> Saved ensemble summary to {summary_path}")


@torch.no_grad()
def predict_test(
    model,
    test_loader,
    device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    tta_hflip: bool,
    bias_json: str | None,
    class_names: list[str],
):
    model.eval()
    all_preds, all_files = [], []
    non_blocking = device.type == "cuda"

    for inputs, fnames in test_loader:
        inputs = inputs.to(device, non_blocking=non_blocking)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs = model(inputs)
            if tta_hflip:
                outputs = 0.5 * (outputs + model(inputs.flip(3)))
        all_preds.append(outputs.float().cpu().numpy())
        all_files.extend(fnames)

    logits = np.vstack(all_preds) if all_preds else np.zeros((0, len(class_names)))
    if bias_json is not None:
        print(f"=> Applying logit bias from {bias_json}")
        logits = apply_logit_bias(logits, bias_json, class_names)
    return all_files, logits


def save_predictions_csv(files, logits, class_names, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(logits, columns=class_names)
    df.insert(0, "ImageName", files)
    csv_path = os.path.join(output_dir, "captcha_predictions.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved predictions: {len(files)} images, shape {df.shape} -> {csv_path}")
    return csv_path


def save_run_config(args, device: torch.device, output_dir: str):
    config = vars(args).copy()
    config["resolved_device"] = str(device)
    if device.type == "cuda":
        config["gpu_name"] = torch.cuda.get_device_name(0)
    cfg_path = os.path.join(output_dir, "run_config.json")
    with open(cfg_path, "w") as f:
        json.dump(config, f, indent=2)


def main():
    args = parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    if args.ensemble_only:
        save_run_config(args, torch.device("cpu"), output_dir)
        run_ensemble(args, output_dir)
        return

    device = resolve_device(args.device)
    if device.type == "cuda":
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        print("Using device: cpu")

    save_run_config(args, device, output_dir)

    best_checkpoint = args.checkpoint or os.path.join(output_dir, "best_model.pth")
    best_logits_path = os.path.join(output_dir, "val_logits.npz")
    bias_json_out = os.path.join(output_dir, "logit_bias_other.json")

    data = load_data(args, device)
    train_loader = data["train_loader"]
    valid_loader = data["valid_loader"]
    test_loader = data["test_loader"]
    num_classes = data["num_classes"]
    class_names = data["class_names"]
    weight_tensor = data["weight_tensor"]

    model = build_model(args, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=weight_tensor.to(device) if args.weight_power != 0.0 else None,
        label_smoothing=args.label_smoothing,
    )

    amp_enabled, amp_dtype, use_scaler = _resolve_amp(device, args.amp_dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    print(f"=> AMP config: enabled={amp_enabled}, dtype={amp_dtype}, grad_scaler={use_scaler}")

    if args.eval_only:
        checkpoint = torch.load(best_checkpoint, weights_only=False, map_location=device)
        state_dict = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"Warning: load_state_dict non-strict | missing={len(missing)}, unexpected={len(unexpected)}")
        valid_loss, valid_acc, valid_f1, valid_report, _ = validate(
            model,
            valid_loader,
            criterion,
            device,
            class_names,
            amp_enabled,
            amp_dtype,
            save_path=best_logits_path,
            tta_hflip=args.val_tta_hflip,
        )
        print(f"Eval-only | ValidLoss={valid_loss:.4f} | ValidAcc={valid_acc:.4f} | ValidF1={valid_f1:.4f}")
        print(valid_report)

        if args.tune_other_bias:
            tune_other_bias(best_logits_path, class_names, bias_json_out)

        files, logits = predict_test(
            model,
            test_loader,
            device,
            amp_enabled,
            amp_dtype,
            args.tta_hflip,
            args.logit_bias_json,
            class_names,
        )
        save_predictions_csv(files, logits, class_names, output_dir)
        return

    set_backbone_trainable(model, freeze_backbone=True, unfreeze_earlier=False, unfreeze_all=False)
    optimizer = build_optimizer(model, args, phase2=False)
    scheduler = make_scheduler(optimizer, args, remaining_epochs=max(1, args.freeze_epochs))

    best_valid_acc = 0.0
    best_state_dict = None
    epochs_without_improvement = 0
    phase2_started = False

    for epoch in range(1, args.epochs + 1):
        if epoch > args.freeze_epochs and not phase2_started:
            print("=> Phase 2: Unfreezing backbone...")
            set_backbone_trainable(
                model,
                freeze_backbone=False,
                unfreeze_earlier=args.unfreeze_layer3,
                unfreeze_all=args.unfreeze_all,
            )
            optimizer = build_optimizer(model, args, phase2=True)
            scheduler = make_scheduler(optimizer, args, remaining_epochs=max(1, args.epochs - epoch + 1))
            phase2_started = True

        mixup_alpha = args.mixup_alpha if epoch <= int(args.epochs * args.mixup_stop_frac) else 0.0
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler,
            amp_enabled,
            amp_dtype,
            mixup_alpha=mixup_alpha,
            grad_clip=args.grad_clip,
        )
        valid_loss, valid_acc, valid_f1, _, _ = validate(
            model,
            valid_loader,
            criterion,
            device,
            class_names,
            amp_enabled,
            amp_dtype,
            tta_hflip=args.val_tta_hflip,
        )
        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(valid_acc)
        else:
            scheduler.step()

        print(
            f"Epoch {epoch:02d}/{args.epochs}: TrainLoss={train_loss:.4f}, TrainAcc={train_acc:.4f} | "
            f"ValidLoss={valid_loss:.4f}, ValidAcc={valid_acc:.4f}, ValidF1={valid_f1:.4f}"
        )

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            epochs_without_improvement = 0
            best_state_dict = copy.deepcopy(model.state_dict())
            if args.save_checkpoint:
                torch.save(
                    {"epoch": epoch, "model_state": best_state_dict, "valid_acc": valid_acc},
                    best_checkpoint,
                )
                print(f"  -> Saved best checkpoint to {best_checkpoint}")
            else:
                print("  -> Updated best weights in memory (checkpoint not saved)")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    valid_loss, valid_acc, valid_f1, valid_report, _ = validate(
        model,
        valid_loader,
        criterion,
        device,
        class_names,
        amp_enabled,
        amp_dtype,
        save_path=best_logits_path,
        tta_hflip=args.val_tta_hflip,
    )
    print(f"\nBest valid acc: {best_valid_acc:.4f} | Final valid acc: {valid_acc:.4f} | Valid F1: {valid_f1:.4f}")
    print("\n=== Validation Classification Report ===")
    print(valid_report)

    if args.tune_other_bias:
        tune_other_bias(best_logits_path, class_names, bias_json_out)

    files, logits = predict_test(
        model,
        test_loader,
        device,
        amp_enabled,
        amp_dtype,
        args.tta_hflip,
        args.logit_bias_json,
        class_names,
    )
    save_predictions_csv(files, logits, class_names, output_dir)


if __name__ == "__main__":
    main()
