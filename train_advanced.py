#!/usr/bin/env python3
"""
Advanced CAPTCHA Image Classification Training Script.
Additions: TTA hflip, --weight-power, val logits saving, logit-bias adjustments.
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
from torch.utils.data import DataLoader, Dataset, Subset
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
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3, help="Classifier LR after unfreeze")
    parser.add_argument("--backbone-lr", type=float, default=1e-4, help="Backbone LR after unfreeze")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--imbalance-mode", type=str, choices=["smoothed", "sqrt_inv", "none"], default="smoothed")
    parser.add_argument("--freq-smooth", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--freeze-epochs", type=int, default=2, help="Epochs to train only fc (head)")
    parser.add_argument("--unfreeze-layer3", action="store_true", help="Also unfreeze layer3 after freeze-epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    # New: TTA and weight options
    parser.add_argument("--tta-hflip", action="store_true", default=False,
                        help="Test-time augmentation with horizontal flip averaging")
    parser.add_argument("--weight-power", type=float, default=0.5,
                        help="Class weight power: 0.0=none, 0.5=sqrt(inv), 1.0=inverse")
    parser.add_argument("--logit-bias-json", type=str, default=None,
                        help="Path to JSON with per-class logit bias adjustments (applied to test preds)")
    parser.add_argument("--tune-other-bias", action="store_true",
                        help="Grid-search Other-class bias offset and write logit-bias JSON")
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

    # Apply transforms properly
    train_dataset = datasets.ImageFolder(args.data_dir, transform=train_transform)
    valid_dataset_orig = datasets.ImageFolder(args.data_dir, transform=val_transform)
    train_dataset = Subset(train_dataset, train_idx)
    valid_dataset = Subset(valid_dataset_orig, valid_idx)

    # Class counts from training split via bincount (fast, no iteration over loader)
    all_train_targets = [targets[i] for i in train_idx]
    class_counts = np.bincount(all_train_targets, minlength=len(class_names))
    print("=== Training Set Class Distribution ===")
    for i, cls in enumerate(class_names):
        count = int(class_counts[i])
        pct = 100.0 * count / len(all_train_targets) if len(all_train_targets) > 0 else 0
        print(f"  {cls:12s}: {count:4d} images ({pct:5.1f}%)")
    print(f"  Total training images: {len(all_train_targets)}")

    # Build class weights using the new --weight-power option
    power = args.weight_power
    if power == 0.0:
        weights = np.ones(len(class_names), dtype=np.float64)
        print("=> No class weighting (weight-power=0.0)")
    elif power == 0.5:
        weights = 1.0 / np.sqrt(class_counts + 1e-6)
        weights = weights / weights.sum() * len(class_names)
        print(f"=> sqrt(inverse freq weights (weight-power=0.5)")
    elif power == 1.0:
        weights = 1.0 / (class_counts + 1e-6)
        weights = weights / weights.sum() * len(class_names)
        print(f"=> inverse freq weights (weight-power=1.0)")
    else:
        # General power: w_i = 1 / (count^power)
        weights = 1.0 / (np.clip(class_counts, 1, None) ** power)
        weights = weights / weights.sum() * len(class_names)
        print(f"=> Custom power weights (weight-power={power})")

    weight_tensor = torch.tensor(weights, dtype=torch.float32)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    return {
        'train_loader': train_loader, 'valid_loader': valid_loader,
        'num_classes': len(class_names), 'class_names': class_names,
        'class_counts': class_counts, 'train_dataset': train_dataset,
        'valid_dataset': valid_dataset, 'weight_tensor': weight_tensor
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
            # Initially freeze all except fc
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


def compute_class_weights_imbalance(class_counts, mode="smoothed", freq_smooth=0.1):
    """Compute class weights from pre-counted class_counts array."""
    if mode == "smoothed":
        weights = (freq_smooth + 1.0) / (class_counts + freq_smooth * len(class_counts))
        weights = weights / weights.sum() * len(class_counts)
    elif mode == "sqrt_inv":
        weights = 1.0 / np.sqrt(class_counts + 1e-6)
        weights = weights / weights.sum() * len(class_counts)
    else:
        weights = None
    return torch.tensor(weights, dtype=torch.float32) if weights is not None else None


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


def _tta_forward(model, input, device):
    """Forward pass with optional horizontal flip TTA."""
    # input: [B, 3, H, W]
    with torch.no_grad():
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
            output1 = model(input)

        # Flip horizontally
        input_flipped = input.flip(3)  # flip along width dimension
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
            output2 = model(input_flipped)

        # Average logits
        output_avg = (output1 + output2) / 2.0
    return output_avg


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, current_epoch=None, freeze_epochs=None):
    model.train()
    losses = AverageMeter()
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        if scaler is not None and scaler.enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        losses.update(loss.item(), inputs.size(0))
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return losses.avg, correct / total


def validate(model, loader, criterion, device, class_names, save_path=None):
    model.eval()
    losses = AverageMeter()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    all_logits = []

    with torch.no_grad():
        with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                losses.update(loss.item(), inputs.size(0))
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
                all_logits.extend(outputs.cpu().numpy())

    avg_loss = losses.avg
    avg_acc = correct / total
    n_classes = len(class_names)
    target_labels = list(range(n_classes))
    avg_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0) if len(set(all_targets)) > 1 else 0.0

    report = classification_report(
        all_targets, all_preds,
        labels=target_labels,
        target_names=class_names,
        zero_division=0
    )

    cm = confusion_matrix(
        all_targets, all_preds,
        labels=target_labels
    ) if all_targets else np.array([[0]])

    # Save logits if path provided
    if save_path is not None:
        np.savez(save_path,
                 logits=np.array(all_logits),
                 targets=np.array(all_targets),
                 class_names=class_names)
        print(f"=> Saved validation logits to {save_path}")

    return avg_loss, avg_acc, avg_f1, report, cm


def apply_logit_bias(logits, bias_json, class_names):
    """Apply per-class logit bias adjustments from a JSON file."""
    import json
    with open(bias_json, 'r') as f:
        bias_dict = json.load(f)

    # Build bias array matching class order
    bias_array = np.zeros(len(class_names))
    for i, cls_name in enumerate(class_names):
        if cls_name in bias_dict:
            bias_array[i] = bias_dict[cls_name]

    # Apply: logits_adjusted = logits + bias
    adjusted_logits = logits + bias_array
    return adjusted_logits


def tune_other_bias(val_logits_path, valid_loader, device, class_names, output_json_path):
    """Grid-search Other-class bias offset to maximize validation accuracy."""
    import json
    import numpy as np
    
    # Load saved logits
    data = np.load(val_logits_path)
    logits = data['logits']
    targets = data['targets']
    
    # Find the index of "Other" class
    other_idx = class_names.index("Other")
    
    # Grid of bias offsets: -0.5 to +2.5 in 0.25 steps
    biases = np.arange(-0.5, 2.75, 0.25)  # -0.5, -0.25, 0.0, 0.25, ..., 2.5
    
    best_accuracy = -1.0
    best_bias = biases[0]
    
    print(f"=== Tuning Other-class bias offset ===")
    print(f"Other class index: {other_idx}")
    print(f"Bias grid: {list(biases)}")
    print(f"Total samples: {len(targets)}")
    print()
    
    for bias in biases:
        # Create bias array: only apply to Other class
        bias_array = np.zeros(len(class_names))
        bias_array[other_idx] = bias
        
        # Apply bias to logits
        adjusted_logits = logits + bias_array
        
        # Compute predictions and accuracy
        preds = np.argmax(adjusted_logits, axis=1)
        accuracy = np.mean(preds == targets)
        
        print(f"  Bias {bias:+.2f}: accuracy = {accuracy:.4f} ({np.sum(preds == targets)}/{len(targets)})")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_bias = bias
    
    print()
    print(f"Best bias offset for 'Other': {best_bias:+.2f} (accuracy: {best_accuracy:.4f})")
    
    # Write JSON file
    bias_dict = {"Other": float(best_bias)}
    with open(output_json_path, 'w') as f:
        json.dump(bias_dict, f, indent=2)
    
    print(f"=== Wrote bias JSON to: {output_json_path} ===")
    print(f"Bias dict: {bias_dict}")
    
    return best_bias


def main():
    args = parse_args()

    # Device setup
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load data
    data = load_data(args)
    train_loader = data['train_loader']
    valid_loader = data['valid_loader']
    num_classes = data['num_classes']
    class_names = data['class_names']
    class_counts = data['class_counts']
    weight_tensor = data['weight_tensor']

    # Build model
    model = build_model(args, num_classes).to(device)
    if model is None:
        print("❌ Model build failed")
        return

    # ==========================================
    # Phase 1: Freeze epochs - train only fc
    # ==========================================
    print(f"=> Phase 1: Freezing backbone, training only fc for {args.freeze_epochs} epochs")

    # Set requires_grad: only fc initially
    for name, param in model.named_parameters():
        if 'fc' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True

    # Build optimizer with only fc params
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # Compute class weights
    criterion = nn.CrossEntropyLoss(weight=weight_tensor.to(device) if weight_tensor is not None else None)

    # Scheduler - created once, will be recreated in Phase 2 if needed
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                                       patience=max(1, args.patience // 2))

    # Early stopping
    best_valid_acc = 0.0
    epochs_without_improvement = 0
    best_checkpoint = os.path.join(args.output_dir, "best_model.pth")
    best_logits_path = os.path.join(args.output_dir, "val_logits.npz")
    os.makedirs(args.output_dir, exist_ok=True)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda")) if device.type == "cuda" else None

    print(f"=> Training: {args.epochs} epochs, freeze-epochs={args.freeze_epochs}, patience={args.patience}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # ==========================================
    # 6. Training Loop with Two-Stage Fine-Tuning
    # ==========================================

    for epoch in range(1, args.epochs + 1):
        # --- Phase 1: Freeze backbone, train fc only ---
        if epoch <= args.freeze_epochs:
            # Ensure only fc is trainable (should already be set, but enforce)
            for name, param in model.named_parameters():
                if 'fc' not in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True

            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler,
                                                     current_epoch=epoch, freeze_epochs=args.freeze_epochs)
        else:
            # --- Phase 2: Unfreeze and train full model ---
            if epoch == args.freeze_epochs + 1:
                print(f"=> Phase 2: Unfreezing backbone...")
                # Unfreeze layer4
                for name, param in model.named_parameters():
                    if 'layer4' in name:
                        param.requires_grad = True

                # Optionally unfreeze layer3
                if args.unfreeze_layer3:
                    for name, param in model.named_parameters():
                        if 'layer3' in name:
                            param.requires_grad = True

                # Rebuild optimizer with all trainable params and differential LR
                decay_names = set()
                no_decay_names = set()
                fc_names = set()

                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    if "bn" in name or "bias" in name:
                        no_decay_names.add(name)
                    elif "fc" in name:
                        fc_names.add(name)
                    else:
                        decay_names.add(name)

                decay_params = [p for n, p in model.named_parameters() if n in decay_names]
                no_decay_params = [p for n, p in model.named_parameters() if n in no_decay_names]
                fc_params = [p for n, p in model.named_parameters() if n in fc_names]

                optimizer = optim.AdamW([
                    {"params": fc_params, "lr": args.lr, "weight_decay": args.weight_decay},
                    {"params": decay_params, "lr": args.backbone_lr, "weight_decay": args.weight_decay},
                    {"params": no_decay_params, "lr": args.backbone_lr, "weight_decay": 0.0}
                ])

                # Recreate scheduler with new optimizer
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                                   patience=max(1, args.patience // 2))

                print(f"=>  Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
                      f"(fc={len(fc_names)}, decay={len(decay_names)}, no-decay={len(no_decay_names)})")

            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)

        # --- Validation ---
        valid_loss, valid_acc, valid_f1, valid_report, valid_cm = validate(
            model, valid_loader, criterion, device, class_names)

        # Step scheduler
        scheduler.step(valid_acc)

        print(f"Epoch {epoch:02d}/{args.epochs}: TrainLoss={train_loss:.4f}, TrainAcc={train_acc:.4f} | "
              f"ValidLoss={valid_loss:.4f}, ValidAcc={valid_acc:.4f}, ValidF1={valid_f1:.4f}")

        # Early stopping check - only save logits when we have a new best model
        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            epochs_without_improvement = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "valid_acc": valid_acc}, best_checkpoint)
            # Save logits alongside the best checkpoint
            valid_loss2, valid_acc2, valid_f2, valid_report2, valid_cm2 = validate(
                model, valid_loader, criterion, device, class_names,
                save_path=best_logits_path)
            print("  → Saved best checkpoint and logits")
        else:
            epochs_without_improvement += 1
            print(f"  ⏳ Patience: {epochs_without_improvement}/{args.patience}")

        if epochs_without_improvement >= args.patience:
            print(f"🛑 Early stopping at epoch {epoch}")
            break

    # ==========================================
    # 7. Load best checkpoint and final evaluate
    # ==========================================
    checkpoint = torch.load(best_checkpoint, weights_only=False, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    # Ensure all params require grad for final evaluation
    for name, param in model.named_parameters():
        param.requires_grad = True

    # Save logits matching the best model weights
    valid_loss, valid_acc, valid_f1, valid_report, valid_cm = validate(
        model, valid_loader, criterion, device, class_names,
        save_path=best_logits_path)

    print(f"\nBest valid acc: {best_valid_acc:.4f} | Final valid acc: {valid_acc:.4f} | Valid F1: {valid_f1:.4f}")
    print("\n=== Validation Classification Report ===")
    print(valid_report)

    # ==========================================
    # 8. Generate Predictions (with optional TTA and logit bias)
    # ==========================================
    model.eval()
    all_preds = []
    all_files = []

    # Create test dataset on the fly with deterministic sorted ordering
    from PIL import Image
    test_img_names = sorted([f for f in os.listdir(args.test_dir) if f.endswith('.png')])

    class TestImageDatasetFN:
        def __init__(self, folder, transform=None):
            self.folder = folder
            self.transform = transform
            self.img_names = test_img_names
        def __len__(self):
            return len(self.img_names)
        def __getitem__(self, idx):
            img_name = self.img_names[idx]
            img_path = os.path.join(self.folder, img_name)
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, img_name

    test_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_dataset = TestImageDatasetFN(args.test_dir, test_transform)

    # Test with optional TTA
    tta = args.tta_hflip
    print(f"=> {'Test-time horizontal flip TTA enabled' if tta else 'Test-time augmentation disabled'}")

    with torch.no_grad():
        for inputs, fnames in DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.num_workers,
                                         pin_memory=(device.type == "cuda")):
            inputs = inputs.to(device)

            if tta:
                # Average logits over original and hflip
                with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                    outputs1 = model(inputs)
                inputs_flipped = inputs.flip(3)
                with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                    outputs2 = model(inputs_flipped)
                outputs = (outputs1 + outputs2) / 2.0
            else:
                with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                    outputs = model(inputs)

            all_preds.extend(outputs.cpu().numpy())
            all_files.extend(fnames)

    # Apply logit bias adjustment if specified
    if args.logit_bias_json is not None:
        print(f"=> Applying logit bias from {args.logit_bias_json}")
        all_preds = apply_logit_bias(np.array(all_preds), args.logit_bias_json, class_names)

    class_order = class_names
    df_data = [[fn] + list(p) for fn, p in zip(all_files, all_preds)]
    import pandas as pd
    df = pd.DataFrame(df_data, columns=["ImageName"] + class_order)
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "captcha_predictions.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved predictions: {len(all_files)} images, shape {df.shape} -> {csv_path}")

    print("\n=== SUMMARY ===")
    print(f"  Stratified split: yes | Imbalance: weight-power={args.weight_power} | Model: {args.model}")
    print(f"  TTA hflip: {args.tta_hflip} | Freeze-epochs: {args.freeze_epochs} | Unfreeze layer3: {args.unfreeze_layer3}")
    print(f"  Best valid acc: {best_valid_acc:.4f} | Final valid acc: {valid_acc:.4f} | Valid F1: {valid_f1:.4f}")
    print(f"  Logits saved: {os.path.basename(best_logits_path)}")
    print(f"  Predictions: {csv_path} (ImageName + {len(class_order)} class logits)")
    if args.logit_bias_json is not None:
        print(f"  Logit bias adjustments applied from: {args.logit_bias_json}")
    
    # Tuner for Other-class bias
    if args.tune_other_bias:
        print()
        print("=== Other-Class Bias Tuning ===")
        tune_other_bias(best_logits_path, valid_loader, device, class_names,
                        os.path.join(args.output_dir, "logit_bias_other.json"))
        print()
        print(f"Run with --logit-bias-json {args.output_dir}/logit_bias_other.json")


if __name__ == "__main__":
    main()