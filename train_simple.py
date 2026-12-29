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

# transforms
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

train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_subset, batch_size=32, shuffle=False)

# Simple CNN model
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 30 * 30, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = SimpleCNN(num_classes=12).to(device)
print(model)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train for 5 epochs
num_epochs = 5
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
    
    print(f"Epoch {epoch+1}/{num_epochs}")
    print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"  Valid Loss: {valid_loss:.4f}, Valid Acc: {valid_acc:.4f}")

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

# Predict on test set - test data has no class folders, just images
test_folder = pathlib.Path("data/test/test_data/test")
# Use ImageFolder but from the parent directory with no target class
# Actually, let's just load images directly
from torchvision import datasets
# Test set has images without class folders - use a custom approach
test_image_files = sorted([f for f in os.listdir(test_folder) if f.endswith('.png')])
print(f"Test image files: {len(test_image_files)}")

# Create a simple dataset for test images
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

# Need to import Image
from PIL import Image

test_dataset = TestImageDataset(test_folder, transform=data_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

all_test_preds = []
all_test_files = []
with torch.no_grad():
    for inputs, fnames in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        # Get softmax probabilities
        probabilities = nn.functional.softmax(outputs, dim=1)
        all_test_preds.extend(probabilities.cpu().numpy())
        all_test_files.extend(fnames)

classes = test_dataset.classes if hasattr(test_dataset, 'classes') else [f"cls_{i}" for i in range(12)]
# Use the original class names
class_names = train_dataset.classes

df = pd.DataFrame(
    [pred for pred in all_test_preds],
    columns=[f"prob_{c}" for c in class_names]
)
df.insert(0, "ImageName", all_test_files)

os.makedirs("prediction", exist_ok=True)
df.to_csv("prediction/captcha_predictions.csv", index=False)
print(f"\nSaved predictions to prediction/captcha_predictions.csv")
print(f"Shape: {df.shape}")