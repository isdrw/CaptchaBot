#!/usr/bin/env python3
import json

# Read current notebook
with open("solve_captcha.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 4: Markdown section 2
cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 2. Actual Training",
        "",
        "### 2.1 If clean data exists, load from clean data folder"
    ]
}
nb["cells"].append(cell)

# Cell 5: Code section 2.1
cell = {
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# Step 2.1: Check for existing clean data, otherwise load from raw",
        "clean_exists = all([",
        "    any(clean_data_dir.iterdir()),",
        "    all((clean_data_dir / cls).exists() for cls in sorted(os.listdir(clean_data_dir)))",
        "])",
        "",
        "if clean_exists:",
        "    print(\"Loading cleaned data from data_clean/\")",
        "    import torchvision.datasets as datasets",
        "    from torchvision import transforms",
        "",
        "    data_transform = transforms.Compose([",
        "        transforms.Resize((120, 120)),",
        "        transforms.ToTensor(),",
        "    ])",
        "",
        "    train_dataset = datasets.ImageFolder(str(clean_data_dir / \"train_val_data\"), transform=data_transform)",
        "else:",
        "    print(\"Loading raw data and creating clean version\")",
        "    data_transform = transforms.Compose([",
        "        transforms.Resize((120, 120)),",
        "        transforms.ToTensor(),",
        "    ])",
        "    train_dataset = datasets.ImageFolder(str(clean_data_dir / \"train_val_data\"), transform=data_transform)"
    ]
}
nb["cells"].append(cell)

# Cell 6: Markdown section 2.2
cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 2.2 Data Augmentation",
        "",
        "Improve data quality using only training-based augmentations: contrast increase, sharpening, greyscale map addition."
    ]
}
nb["cells"].append(cell)

# Cell 7: Code section 2.2
cell = {
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# Step 2.2: Data augmentation for training only",
        "import torchvision.transforms as T",
        "",
        "# Training transforms with augmentation",
        "train_transform = T.Compose([",
        "    T.Resize((120, 120)),",
        "    T.RandomContrast(factor=0.5),",
        "    T.RandomApply([",
        "        T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))",
        "    ], p=0.3),",
        "    T.RandomApply([",
        "        T.Grayscale(num_output_channels=3)",
        "    ], p=0.2),",
        "    T.ToTensor(),",
        "    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
        "])",
        "",
        "# Validation transforms - no augmentation, deterministic",
        "val_transform = T.Compose([",
        "    T.Resize((120, 120)),",
        "    T.ToTensor(),",
        "    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
        "])"
    ]
}
nb["cells"].append(cell)

with open("solve_captcha.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("4 more cells added (total:", len(nb["cells"]), ")")