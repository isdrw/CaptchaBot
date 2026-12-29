import os
import pathlib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import f1_score, classification_report
import numpy as np
import pandas as pd

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# transforms with augmentation
data_transform = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load full training dataset
train_folder = pathlib.Path("data/train_val/train_val_data")
train_dataset = datasets.ImageFolder(str(train_folder), transform=data_transform)
print(f"Total training images: {len(train_dataset)}")
print(f"Classes: {train_dataset.classes}")
print(f"Class to idx: {train_dataset.class_to_idx}")

# Split 80/20 train/valid
no_train = int(0.8 * len(train_dataset))
no_valid = len(train_dataset) - no_train
train_subset, valid_subset = random_split(
    train_dataset, [no_train, no_valid],
    generator=torch.Generator().manual_seed(42)
)

# Enhanced training transforms with augmentation
train_transform = transforms.Compose([
    transforms.Resize((120, 120)),
    # Random horizontal flip
    transforms.RandomHorizontalFlip(p=0.5),
    # Random rotation up to 15 degrees
    transforms.RandomRotation(degrees=15),
    # Color jitter for brightness, contrast, saturation
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    # Gaussian blur
    transforms.RandomApply([
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
    ], p=0.3),
    # Random grayscale
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Validation transforms - deterministic, no augmentation
val_transform = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Re-datasets with proper transforms
train_dataset2 = datasets.ImageFolder(str(train_folder), transform=train_transform)
valid_dataset = datasets.ImageFolder(str(train_folder), transform=val_transform)

train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_subset, batch_size=32, shuffle=False)

# Better CNN model with BatchNorm and Dropout
class ImprovedCNN(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 30 * 30, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = ImprovedCNN(num_classes=12).to(device)
print(model)

# Loss and optimizer with weight decay (L2 regularization)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

# Learning rate scheduler - reduce when validation plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=2, 
)

# Train for 10 epochs with early stopping potential
num_epochs = 10
best_valid_acc = 0.0
patience = 5
epochs_without_improvement = 0

for epoch in range(num_epochs):
    # Training
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_acc = correct / total
    train_loss = running_loss / len(train_loader)
    
    # Validation
    model.eval()
    valid_loss = 0.0
    valid_correct = 0
    valid_total = 0
    
    with torch.no_grad():
        for inputs, labels in valid_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            valid_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            valid_total += labels.size(0)
            valid_correct += (predicted == labels).sum().item()
    
    valid_acc = valid_correct / valid_total
    valid_loss = valid_loss / len(valid_loader)
    
    # Step the scheduler
    scheduler.step(valid_acc)
    
    print(f"Epoch {epoch+1}/{num_epochs}")
    print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"  Valid Loss: {valid_loss:.4f}, Valid Acc: {valid_acc:.4f}")
    print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
    
    # Early stopping check
    if valid_acc > best_valid_acc:
        best_valid_acc = valid_acc
        epochs_without_improvement = 0
        # Save best model
        torch.save(model.state_dict(), "best_captcha_model.pth")
        print(f"  -> New best model saved! (valid acc: {best_valid_acc:.4f})")
    else:
        epochs_without_improvement += 1
        print(f"  -> No improvement. Patience: {epochs_without_improvement}/{patience}")
        
    if epochs_without_improvement >= patience:
        print(f"Early stopping triggered after {epoch+1} epochs")
        break

# Load best model weights
model.load_state_dict(torch.load("best_captcha_model.pth", weights_only=True))

# Get predictions on training subset for metrics
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
f1 = f1_score(all_labels, all_preds, average='macro')
print(f"\nTraining subset accuracy: {accuracy:.4f}")
print(f"Training subset F1 (macro): {f1:.4f}")
print("\nClassification Report:")
target_names = train_dataset.classes
print(classification_report(all_labels, all_preds, target_names=target_names))

# Predict on test set
test_folder = pathlib.Path("data/test/test_data/test")
from PIL import Image

class TestImageDataset(torch.utils.data.Dataset):
    def __init__(self, folder, transform=None):
        self.folder = folder
        self.transform = transform
        self.img_names = [f for f in os.listdir(folder) if f.endswith('.png')]
    def __len__(self):
        return len(self.img_names)
    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.folder, img_name)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, img_name

test_dataset = TestImageDataset(test_folder, transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Get class order from training
class_order = ['Bicycle', 'Bridge', 'Bus', 'Car', 'Chimney', 'Crosswalk', 'Hydrant', 'Motorcycle', 'Other', 'Palm', 'Stair', 'Traffic Light']

all_test_preds = []
all_test_files = []
with torch.no_grad():
    for inputs, fnames in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        # Output logits (raw, unrestricted values - matching DummyPrediction.csv format)
        all_test_preds.extend(outputs.cpu().numpy())
        all_test_files.extend(fnames)

df_data = []
for i, fname in enumerate(all_test_files):
    row = [fname] + list(all_test_preds[i])
    df_data.append(row)

columns = ['ImageName'] + class_order
df = pd.DataFrame(df_data, columns=columns)

os.makedirs("prediction", exist_ok=True)
df.to_csv("prediction/captcha_predictions.csv", index=False)
print(f"\nSaved predictions to prediction/captcha_predictions.csv")
print(f"Shape: {df.shape}")
print("\nFirst few rows:")
print(df.head(3).to_string())

# Clean up model file
if os.path.exists("best_captcha_model.pth"):
    os.remove("best_captcha_model.pth")
    print("\nCleaned up best_captcha_model.pth")
