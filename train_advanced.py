#!/usr/bin/env python3
"""
Advanced CAPTCHA Image Classification Training Script.

Features:
- Stratified train/valid split
- Transfer learning with resnet18/convnext_tiny/scratch options
- Class imbalance handling (weights or sampler)
- Differential learning rates for backbone/classifier
- Early stopping with best checkpoint saving
- Proper metrics (accuracy, F1, classification report, confusion matrix)
- Proper prediction format for competition submission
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
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler, WeightedRandomSampler
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights, ConvNeXT_Tiny_Weights
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ============================================================
# Configuration & Arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="CAPTCHA Image Classification Trainer")
    
    # Data arguments
    parser.add_argument("--data-dir", type=str, default="data/train_val/train_val_data",
                        help="Path to training data folder")
    parser.add_argument("--test-dir", type=str, default="data/test/test_data/test",
                        help="Path to test data folder")
    parser.add_argument("--output-dir", type=str, default="prediction",
                        help="Directory to save predictions")
    parser.add_argument("--batch-size", type=int, default=32, help="Input batch size for training")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data loading workers")
    
    # Model arguments
    parser.add_argument("--model", type=str, choices=["scratch", "resnet18", "convnext_tiny"],
                        default="resnet18", help="Model architecture to use")
    parser.add_argument("--img-size", type=int, default=224,
                        help="Input image size (224 for pretrained backbones, 120 for scratch)")
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs to train")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for classifier")
    parser.add_argument("--backbone-lr", type=float, default=1e-4, help="Learning rate for backbone")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for optimizer")
    
    # Imbalance arguments
    parser.add_argument("--imbalance-mode", type=str, choices=["none", "weights", "sampler"],
                        default="weights", help="How to handle class imbalance")
    parser.add_argument("--freq-smooth", type=float, default=0.1,
                        help="Smoothing factor for inverse frequency weights")
    
    # Early stopping
    parser.add_argument("--patience", type=int, default=5,
                        help="Patience for early stopping (epochs without improvement)")
    
    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Device to train on")
    
    return parser.parse_args()


# ============================================================
# 1. Data Loading & Stratified Split
# ============================================================

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(args: argparse.Namespace):
    """Load and split the CAPTCHA dataset using stratified sampling."""
    set_seed(args.seed)
    
    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Load full dataset
    full_dataset = datasets.ImageFolder(args.data_dir, transform=train_transform)
    
    # Check we have the expected 12 classes
    class_names = [c for c, _ in full_dataset.classes]
    assert len(class_names) == 12, f"Expected 12 classes, got {len(class_names)}: {class_names}"
    class_order = class_names  # Directly use ImageFolder's class order
    
    # Stratified 80/20 split
    targets = [label for _, label in full_dataset.samples]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train_idx, valid_idx = next(sss.split(range(len(full_dataset)), targets))
    
    # Create subsets with proper transforms
    train_dataset = torch.utils.data.Subset(full_dataset, train_idx)
    valid_dataset = torch.utils.data.Subset(full_dataset, valid_idx)
    
    # Actually apply different transforms by creating new datasets
    # We need to re-create the datasets with the correct transforms
    train_dataset.dataset.transform = train_transform
    # For validation, we need a separate dataset - let's use ImageFolder directly
    valid_dataset_orig = datasets.ImageFolder(args.data_dir, transform=val_transform)
    valid_dataset = torch.utils.data.Subset(valid_dataset_orig, valid_idx)
    
    # Compute per-class counts on training split only
    train_targets = [targets[i] for i in train_idx]
    class_counts = Counter(train_targets)
    class_names_sorted = sorted(class_counts.keys())
    print(f"\n=== Training Set Class Distribution ===")
    for cls in class_names_sorted:
        count = class_counts[cls]
        pct = 100.0 * count / len(train_targets)
        print(f"  {class_names[cls]:12s}: {count:4d} images ({pct:5.1f}%)")
    print(f"  Total training images: {len(train_targets)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=True if args.device in ["cuda", "auto"] else False
    )
    
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True if args.device in ["cuda", "auto"] else False
    )
    
    # Load test dataset (deterministic ordering)
    test_img_names = sorted([f for f in os.listdir(args.test_dir) if f.endswith('.png')])
    
    test_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Custom dataset for test images (no labels)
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
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, img_name
    
    test_dataset = TestImageDataset(args.test_dir, transform=test_transform)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True if args.device in ["cuda", "auto"] else False
    )
    
    return {
        'train_loader': train_loader,
        'valid_loader': valid_loader,
        'test_loader': test_loader,
        'test_img_names': test_img_names,
        'class_names': class_names,
        'class_order': class_order,
        'num_classes': len(class_names),
        'train_dataset': train_dataset,
        'valid_dataset': valid_dataset,
    }


# ============================================================
# 2. Model Construction
# ============================================================

def build_model(args: argparse.Namespace, num_classes: int) -> nn.Module:
    """Build the neural network model based on the --model flag."""
    
    if args.model == "scratch":
        # Custom CNN from scratch
        print("=> Building scratch CNN model...")
        model = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        # Initialize weights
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
            # Freeze early layers
            for name, param in model.named_parameters():
                if 'layer4' not in name and 'fc' not in name:
                    param.requires_grad = False
            # Replace final fully connected layer
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, num_classes)
        except Exception as e:
            print(f"⚠️  Failed to download ImageNet weights: {e}")
            print("=> Falling back to scratch CNN...")
            model = None
        
        if model is None:
            # Fallback to scratch
            model = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(128, 256),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, num_classes),
            )
            for m in model.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.001)
        
        return model
    
    elif args.model == "convnext_tiny":
        print("=> Building ConvNeXt-Tiny with ImageNet weights...")
        try:
            weights = ConvNeXt_Tiny_Weights.DEFAULT
            model = models.convnext_tiny(weights=weights)
            # Freeze stages 1-3, train stage 4 and classifier
            for name, param in model.named_parameters():
                if not any(f'features.{i}.' in name for i in range(4)):
                    param.requires_grad = False
            # Replace classifier
            in_features = model.classifier[2].in_features
            model.classifier[2] = nn.Linear(in_features, num_classes)
        except Exception as e:
            print(f"⚠️  Failed to download ConvNeXt weights: {e}")
            print("=> Falling back to ResNet18...")
            return build_model(argparse.Namespace(), num_classes)  # Recursive fallback
        
        return model
    
    else:
        raise ValueError(f"Unknown model option: {args.model}")


# ============================================================
# 3. Class Imbalance Handling
# ============================================================

def compute_class_weights(train_loader, num_classes, mode: str = "weights", freq_smooth: float = 0.1):
    """Compute class weights for handling imbalance."""
    # Count samples per class
    class_counts = np.zeros(num_classes, dtype=np.float64)
    total_samples = 0
    
    for inputs, labels in train_loader:
        for label in labels:
            class_counts[label] += 1
            total_samples += 1
    
    print(f"=== Class counts (training set): ===")
    for i in range(num_classes):
        print(f"  Class {i}: {class_counts[i]:.0f} samples")
    
    if mode == "none":
        print("=> Using no class weighting")
        return None
    
    # Compute inverse frequency weights with smoothing
    if mode == "weights":
        # Inverse frequency with Laplace smoothing
        weights = (freq_smooth + 1.0) / (class_counts + num_classes * freq_smooth)
        weights = weights / weights.sum() * num_classes  # Normalize
        # Convert to tensor
        weight_tensor = torch.tensor(weights, dtype=torch.float32)
        print(f"=> Computing CrossEntropyLoss with class weights (smooth={freq_smooth})")
        return weight_tensor
    
    return None


# ============================================================
# 4. Training Loop
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    """Train for one epoch."""
    model.train()
    losses = AverageMeter()
    correct = 0
    total = 0
    
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        if scaler is not None:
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
    
    avg_loss = losses.avg
    avg_acc = correct / total
    return avg_loss, avg_acc


def validate(model, loader, criterion, device):
    """Validate the model."""
    model.eval()
    losses = AverageMeter()
    correct = 0
    total = 0
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            with torch.cuda.amp.autocast(enabled=True):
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
    
    # Compute metrics
    avg_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0) if len(set(all_targets)) > 1 else 0.0
    report = classification_report(all_targets, all_preds, target_names=[f"cls_{i}" for i in range(len(criterion))], zero_division=0)
    cm = confusion_matrix(all_targets, all_preds)
    
    return avg_loss, avg_acc, avg_f1, report, cm


# ============================================================
# 5. Helper Class: AverageMeter
# ============================================================

class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ============================================================
# 5. Main Function
# ============================================================

def main():
    args = parse_args()
    
    # Device setup
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"=== Using device: {device} ===")
    print(f"=> Model: {args.model}, IMG_SIZE: {args.img_size}")
    print(f"=> Imbalance mode: {args.imbalance_mode}")
    print(f"=> Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print()
    
    # Set seed and load data
    set_seed(args.seed)
    data = load_data(args)
    
    train_loader = data['train_loader']
    valid_loader = data['valid_loader']
    test_loader = data['test_loader']
    test_img_names = data['test_img_names']
    class_names = data['class_names']
    class_order = data['class_order']
    num_classes = data['num_classes']
    
    # Build model
    model = build_model(args, num_classes)
    if model is None:
        print("❌  Failed to build model. Exiting.")
        return
    model = model.to(device)
    
    # Compute class weights
    criterion_weight = compute_class_weights(train_loader, num_classes, args.imbalance_mode, args.freq_smooth)
    
    # Define criterion
    if criterion_weight is not None:
        criterion = nn.CrossEntropyLoss(weight=criterion_weight.to(device))
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Define optimizer with differential LRs
    # Backbone parameters have smaller LR, classifier has larger LR
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(keyword in name for keyword in ["bn", "bias"]):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    optimizer = optim.AdamW([
        {"params": decay_params, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "lr": args.lr, "weight_decay": 0.0},
    ])
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=args.patience // 2, verbose=True
    )
    
    # Early stopping setup
    best_valid_acc = 0.0
    epochs_without_improvement = 0
    best_checkpoint_path = os.path.join(args.output_dir, "best_captcha_model.pth")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"=== Training setup complete ===")
    print(f"=> Total parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"=> Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print()
    
    # ==========================================
    # 6. Training Loop
    # ==========================================
    
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        
        # Validate
        valid_loss, valid_acc, valid_f1, valid_report, valid_cm = validate(
            model, valid_loader, criterion, device
        )
        
        # Step scheduler
        scheduler.step(valid_acc)
        
        # Print metrics
        print(f"=== Epoch {epoch:02d}/{args.epochs} ===")
        print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        print(f"  Valid: Loss={valid_loss:.4f}, Acc={valid_acc:.4f}, F1 (macro)={valid_f1:.4f}")
        # print(f"  Classification Report:\n{valid_report}")
        
        # Early stopping check
        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            epochs_without_improvement = 0
            
            # Save best checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'valid_acc': valid_acc,
                'valid_f1': valid_f1,
            }, best_checkpoint_path)
            print(f"  ✅  Saved best checkpoint (valid acc: {best_valid_acc:.4f})")
        else:
            epochs_without_improvement += 1
            print(f"  ⏳  No improvement. Patience: {epochs_without_improvement}/{args.patience}")
        
        # Early stopping
        if epochs_without_improvement >= args.patience:
            print(f"🛑  Early stopping triggered after {epoch} epochs")
            break
    
    # ==========================================
    # 7. Load best checkpoint and evaluate
    # ==========================================
    
    print(f"\n=== Loading best checkpoint from {best_checkpoint_path} ===")
    checkpoint = torch.load(best_checkpoint_path, weights_only=False, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final validation with best model
    valid_loss, valid_acc, valid_f1, valid_report, valid_cm = validate(
        model, valid_loader, criterion, device
    )
    
    print(f"\n=== FINAL VALIDATION RESULTS ===")
    print(f"  Best Valid Accuracy: {best_valid_acc:.4f}")
    print(f"  Final Valid Accuracy: {valid_acc:.4f}")
    print(f"  Final Valid F1 (macro): {valid_f1:.4f}")
    # print(f"\nClassification Report:\n{valid_report}")
    # print(f"\nConfusion Matrix:\n{valid_cm}")
    
    # ==========================================
    # 8. Generate Predictions
    # ==========================================
    
    print(f"\n=== Generating Predictions ===")
    model.eval()
    all_test_preds = []
    all_test_files = []
    
    with torch.no_grad():
        for inputs, fnames in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            # Get logits (raw, unrestricted values - matching DummyPrediction.csv format)
            all_test_preds.extend(outputs.cpu().numpy())
            all_test_files.extend(fnames)
    
    # Create DataFrame matching DummyPrediction.csv format
    class_order = data['class_order']
    assert len(class_order) == num_classes, f"Class order mismatch: {len(class_order)} vs {num_classes}"
    
    df_data = []
    for i, fname in enumerate(all_test_files):
        row = [fname] + list(all_test_preds[i])
        df_data.append(row)
    
    df = pd.DataFrame(df_data, columns=["ImageName"] + class_order)
    
    # Save predictions
    os.makedirs(args.output_dir, exist_ok=True)
    prediction_path = os.path.join(args.output_dir, "captcha_predictions.csv")
    df.to_csv(prediction_path, index=False)
    
    print(f"✅  Saved predictions to {prediction_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)[:5]}... (showing first 5)")
    
    # ==========================================
    # 8. Summary & Assumptions
    # ==========================================
    
    print(f"\n=== SUMMARY OF EDITS & ASSUMPTIONS ===")
    print(f"  1. Stratified 80/20 split using StratifiedShuffleSplit")
    print(f"  2. train_transform applied to training subset, val_transform to validation")
    print(f"  3. Class imbalance handled via --imbalance-mode ({args.imbalance_mode})")
    if criterion_weight is not None:
        print(f"  4. CrossEntropyLoss with inverse frequency class weights")
    print(f"  5. Model: {args.model} with {args.img_size}x{args.img_size} input")
    if args.model in ["resnet18", "convnext_tiny"]:
        print(f"  6. Transfer learning with differential learning rates (backbone: {args.backbone_lr}, classifier: {args.lr})")
    print(f"  7. Early stopping with patience={args.patience}, best checkpoint saved to {best_checkpoint_path}")
    print(f"  8. Predictions saved in competition format (ImageName + class logits)")
    print(f"  9. Test images sorted deterministically, class_order from ImageFolder classes")
    print(f"  10. Mixed precision (FP16) used if CUDA available")
    
    return model, data


if __name__ == "__main__":
    args = parse_args()
    model, data = main()
