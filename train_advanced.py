#!/usr/bin/env python3
"""
Advanced CAPTCHA Image Classification Training Script.
Addresses: stratified split, class imbalance, transfer learning, differential LR, early stopping.
"""

import argparse
import os
import pathlib
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset, SubsetRandomSampler, WeightedRandomSampler
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="CAPTCHA Trainer")
    parser.add_argument("--data-dir", type=str, default="data/train_val/train_val_data")
    parser.add_argument("--test-dir", type=str, default="data/test/test_data/test")
    parser.add_argument("--output-dir", type=str, default="prediction")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--model", type=str, choices=["scratch", "resnet18"], default="resnet18")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3, help="Classifier LR")
    parser.add_argument("--backbone-lr", type=float, default=1e-4, help="Backbone LR")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--imbalance-mode", type=str, choices=["none", "weights"], default="weights")
    parser.add_argument("--freq-smooth", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def load_data(args):
    set_seed(args.seed)

    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    full_dataset = datasets.ImageFolder(args.data_dir, transform=train_transform)
    class_names = full_dataset.classes
    assert len(class_names) == 12, f"Expected 12 classes, got {len(class_names)}"

    targets = [label for _, label in full_dataset.samples]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train_idx, valid_idx = next(sss.split(range(len(full_dataset)), targets))

    # Apply transforms properly - train gets train_transform, val gets val_transform
    train_dataset = datasets.ImageFolder(args.data_dir, transform=train_transform)
    valid_dataset_orig = datasets.ImageFolder(args.data_dir, transform=val_transform)
    train_dataset = Subset(train_dataset, train_idx)
    valid_dataset = Subset(valid_dataset_orig, valid_idx)

    # Class counts on training split only
    train_targets = [targets[i] for i in train_idx]
    class_counts = Counter(train_targets)
    print("=== Training Set Class Distribution ===")
    for i, cls in enumerate(class_names):
        count = class_counts.get(i, 0)
        pct = 100.0 * count / len(train_targets) if len(train_targets) > 0 else 0
        print(f"  {cls:12s}: {count:4d} images ({pct:5.1f}%)")
    print(f"  Total training images: {len(train_targets)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # Test dataset
    test_img_names = sorted([f for f in os.listdir(args.test_dir) if f.endswith('.png')])

    class TestImageDataset(Dataset):
        def __init__(self, folder, transform=None):
            self.folder = folder
            self.transform = transform
            self.img_names = sorted([f for f in os.listdir(folder) if f.endswith('.png')])
        def __len__(self):
            return len(self.img_names)
        def __getitem__(self, idx):
            img_name = self.img_names[idx]
            img_path = os.path.join(self.folder, img_name)
            from PIL import Image
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, img_name

    test_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_dataset = TestImageDataset(args.test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers, pin_memory=True)

    return {
        'train_loader': train_loader, 'valid_loader': valid_loader, 'test_loader': test_loader,
        'test_img_names': test_img_names, 'class_names': class_names, 'class_order': class_names,
        'num_classes': len(class_names), 'train_dataset': train_dataset, 'valid_dataset': valid_dataset
    }


def build_model(args, num_classes):
    if args.model == "scratch":
        print("=> Building scratch CNN...")
        model = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.001)
        return model

    elif args.model == "resnet18":
        print("=> Building ResNet18 with ImageNet weights...")
        try:
            weights = ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
            # Freeze all layers except fc
            for name, param in model.named_parameters():
                if 'fc' not in name:
                    param.requires_grad = False
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, num_classes)
        except Exception as e:
            print(f"Failed ImageNet weights: {e}, using scratch")
            model = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1),
                nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                nn.MaxPool2d(2, stride=2),
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.5),
                nn.Linear(256, num_classes)
            )
            for m in model.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.001)
        return model

    return None


def compute_class_weights(train_loader, num_classes, mode="weights", freq_smooth=0.1):
    class_counts = np.zeros(num_classes, dtype=np.float64)
    total = 0
    for _, labels in train_loader:
        for label in labels:
            class_counts[label] += 1
            total += 1
    print("Class counts:", dict(enumerate(class_counts)))
    if mode == "none":
        print("=> No class weighting")
        return None
    weights = (freq_smooth + 1.0) / (class_counts + num_classes * freq_smooth)
    weights = weights / weights.sum() * num_classes
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    print(f"=> Loss with smoothed inverse freq weights (smooth={freq_smooth})")
    return weight_tensor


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


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    losses = AverageMeter()
    correct = 0
    total = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        losses.update(loss.item(), inputs.size(0))
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return losses.avg, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    losses = AverageMeter()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        with torch.cuda.amp.autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        losses.update(loss.item(), inputs.size(0))
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
    avg_loss = losses.avg
    avg_acc = correct / total
    n_classes = len(set(all_targets)) if all_targets else 0
    avg_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0) if n_classes > 1 else 0.0
    # Create target names safely
    n_classes_cnt = max(all_targets) + 1 if all_targets else 0
    target_names = [f"cls_{i}" for i in range(n_classes_cnt)]
    report = classification_report(all_targets, all_preds, target_names=target_names, zero_division=0)
    cm = confusion_matrix(all_targets, all_preds) if all_targets else np.array([[0]])
    return avg_loss, avg_acc, avg_f1, report, cm


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    print(f"Model: {args.model}, IMG_SIZE: {args.img_size}, Epochs: {args.epochs}")
    print(f"Imbalance mode: {args.imbalance_mode}")

    set_seed(args.seed)
    data = load_data(args)
    train_loader = data['train_loader']
    valid_loader = data['valid_loader']
    test_loader = data['test_loader']
    num_classes = data['num_classes']
    class_names = data['class_names']

    model = build_model(args, num_classes).to(device)
    if model is None:
        print("❌ Model build failed")
        return

    weight_tensor = compute_class_weights(train_loader, num_classes, args.imbalance_mode, args.freq_smooth)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor.to(device) if weight_tensor is not None else None)

    # Differential LR - group parameters that require grad
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bn" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = optim.AdamW([
        {"params": decay_params, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "lr": args.lr, "weight_decay": 0.0}
    ])

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                                       patience=args.patience // 2)

    best_valid_acc = 0.0
    epochs_without_improvement = 0
    best_checkpoint = os.path.join(args.output_dir, "best_model.pth")
    os.makedirs(args.output_dir, exist_ok=True)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    print(f"=== Training: {args.epochs} epochs, patience={args.patience} ===")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        valid_loss, valid_acc, valid_f1, valid_report, valid_cm = validate(model, valid_loader, criterion, device)

        scheduler.step(valid_acc)

        print(f"Epoch {epoch:02d}/{args.epochs}: TrainLoss={train_loss:.4f}, TrainAcc={train_acc:.4f} | "
              f"ValidLoss={valid_loss:.4f}, ValidAcc={valid_acc:.4f}, ValidF1={valid_f1:.4f}")

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            epochs_without_improvement = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "opt_state": optimizer.state_dict(),
                        "valid_acc": valid_acc}, best_checkpoint)
            print("  → Saved best checkpoint")
        else:
            epochs_without_improvement += 1
            print(f"  ⏳ Patience: {epochs_without_improvement}/{args.patience}")

        if epochs_without_improvement >= args.patience:
            print(f"🛑 Early stopping at epoch {epoch}")
            break

    # Load best and evaluate
    checkpoint = torch.load(best_checkpoint, weights_only=False, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    valid_loss, valid_acc, valid_f1, _, _ = validate(model, valid_loader, criterion, device)
    print(f"\nBest valid acc: {best_valid_acc:.4f} | Final valid acc: {valid_acc:.4f} | Valid F1: {valid_f1:.4f}")

    # Predictions
    model.eval()
    all_preds = []
    all_files = []
    with torch.no_grad():
        for inputs, fnames in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            all_preds.extend(outputs.cpu().numpy())
            all_files.extend(fnames)

    class_order = data['class_order']
    df_data = [[fn] + list(p) for fn, p in zip(all_files, all_preds)]
    import pandas as pd
    df = pd.DataFrame(df_data, columns=["ImageName"] + class_order)
    os.makedirs(args.output_dir, exist_ok=True)
    df.to_csv(os.path.join(args.output_dir, "captcha_predictions.csv"), index=False)
    print(f"Saved predictions: {len(all_files)} images, shape {df.shape}")

    print("\n=== SUMMARY ===")
    print(f"  Stratified split: yes | Imbalance: {args.imbalance_mode} | Model: {args.model}")
    print(f"  Best valid acc: {best_valid_acc:.4f} | Final valid acc: {valid_acc:.4f} | Valid F1: {valid_f1:.4f}")
    print(f"  Predictions: prediction/captcha_predictions.csv (ImageName + {len(class_order)} class logits)")


if __name__ == "__main__":
    main()