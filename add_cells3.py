#!/usr/bin/env python3
import json

# Read current notebook
with open("solve_captcha.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 8: Markdown section 2.3
cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 2.3 Model Choice",
        "",
        "Select model architecture in one place - CNN classifier with 12 output classes."
    ]
}
nb["cells"].append(cell)

# Cell 9: Code section 2.3
src = [
    "# Step 2.3: Model choice - select architecture here",
    "",
    "import torch.nn as nn",
    "",
    "# Improved CNN with BatchNorm and Dropout",
    "class ImprovedCNN(nn.Module):",
    "    def __init__(self, num_classes=12):",
    "        super().__init__(),
    "        self.features = nn.Sequential(",
    "            nn.Conv2d(3, 32, kernel_size=3, padding=1),",
    "            nn.BatchNorm2d(32),",
    "            nn.ReLU(),
    "            nn.MaxPool2d(2),
    "            nn.Dropout2d(0.25),
    "            nn.Conv2d(32, 64, kernel_size=3, padding=1),
    "            nn.BatchNorm2d(64),
    "            nn.ReLU,",
    "            nn.MaxPool2d(2),
    "            nn.Dropout2d(0.25),
    "        ),",
    "        self.classifier = nn.Sequential(",
    "            nn.Flatten(),
    "            nn.Linear(64 * 30 * 30, 256),
    "            nn.BatchNorm1d(256),
    "            nn.ReLU(),
    "            nn.Dropout(0.5),
    "            nn.Linear(256, num_classes),
    "        ),
    "",
    "    def forward(self, x):",
    "        x = self.features(x),
    "        x = self.classifier(x),
    "        return x,
    "",
    "# Select model - change this line to switch models",
    "model = ImprovedCNN(num_classes=12)"
]
cell = {
    "cell_type": "code",
    "metadata": {},
    "source": src
}
nb["cells"].append(cell)

# Cell 10: Markdown section 2.4
cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 2.4 The Training Loop",
        "",
        "Train the model using CNN. Criterion is accuracy. Output logits/softmax - no rounded values or single prediction values."
    ]
}
nb["cells"].append(cell)

# Cell 11: Code section 2.4
src = [
    "# Step 2.4: Training loop",
    "import torch,",
    "import torch.nn as nn,",
    "import torch.optim as optim,",
    "from torch.utils.data import DataLoader,",
    "from torch.utils.data import random_split,",
    "",
    "# Define device",
    "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\"),",
    "",
    "# Move model to device",
    "model = model.to(device),",
    "",
    "# Loss - CrossEntropyLoss takes logits",
    "criterion = nn.CrossEntropyLoss(),",
    "",
    "# Optimizer with weight decay",
    "optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4),",
    "",
    "# Dataloaders",
    "batch_size = 32,",
    "train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True),",
    "",
    "# Split training for validation",
    "no_train = int(0.8 * len(train_dataset)),",
    "no_valid = len(train_dataset) - no_train,",
    "train_subset, valid_subset = random_split(",
    "    train_dataset, [no_train, no_valid],",
    "    generator=torch.Generator().manual_seed(42),",
    "),",
    "",
    "train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True),",
    "valid_loader = DataLoader(valid_subset, batch_size=batch_size, shuffle=False),",
    "",
    "# Training loop",
    "num_epochs = 10,",
    "epochs_without_improvement = 0,",
    "best_valid_acc = 0.0,",
    "patience = 5,",
    "",
    "for epoch in range(num_epochs):",
    "    # Training phase",
    "    model.train(),",
    "    running_loss = 0.0,",
    "    correct = 0,",
    "    total = 0,",
    "",
    "    for inputs, labels in train_loader:",
    "        inputs, labels = inputs.to(device), labels.to(device),",
    "",
    "        optimizer.zero_grad(),",
    "        outputs = model(inputs),",
    "        loss = criterion(outputs, labels),",
    "        loss.backward(),",
    "        optimizer.step(),",
    "",
    "        running_loss += loss.item(),",
    "        _, predicted = torch.max(outputs.data, 1),",
    "        total += labels.size(0),",
    "        correct += (predicted == labels).sum().item(),",
    "",
    "    train_acc = correct / total,",
    "    train_loss = running_loss / len(train_loader),",
    "",
    "    # Validation phase",
    "    model.eval(),",
    "    valid_loss = 0.0,",
    "    valid_correct = 0,",
    "    valid_total = 0,",
    "",
    "    with torch.no_grad():",
    "        for inputs, labels in valid_loader:",
    "            inputs, labels = inputs.to(device), labels.to(device),",
    "            outputs = model(inputs),",
    "            loss = criterion(outputs, labels),",
    "            valid_loss += loss.item(),",
    "            _, predicted = torch.max(outputs.data, 1),",
    "            valid_total += labels.size(0),",
    "            valid_correct += (predicted == labels).sum().item(),",
    "",
    "    valid_acc = valid_correct / valid_total,",
    "    valid_loss = valid_loss / len(valid_loader),",
    "",
    "    # Early stopping check",
    "    if valid_acc > best_valid_acc:",
    "        best_valid_acc = valid_acc,",
    "        epochs_without_improvement = 0,",
    "        torch.save(model.state_dict(), \"best_captcha_model.pth),",
    "        print(f\"New best model saved! (valid acc: {best_valid_acc:.4f})\"),",
    "    else:",
    "        epochs_without_improvement += 1,",
    "        print(f\"No improvement. Patience: {epochs_without_improvement}/{patience}\"),",
    "",
        "    if epochs_without_improvement >= patience:",
    "        print(f\"Early stopping triggered after {epoch+1} epochs\"),",
    "        break,",
    "",
        "# Load best model weights",
    "model.load_state_dict(torch.load(\"best_captcha_model.pth\", weights_only=True))"
]
cell = {
    "cell_type": "code",
    "metadata": {},
    "source": src
}
nb["cells"].append(cell)

with open("solve_captcha.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("5 more cells added (total:", len(nb["cells"]), ")")