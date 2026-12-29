#!/usr/bin/env python3
import json
import os

# Read current notebook
with open("solve_captcha.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 1: Markdown header
cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# CAPTCHA Image Classification - ML1 WS 2026/27",
        "",
        "Solving CAPTCHA images using CNN classification.",
        "",
        "Dataset: 12 classes (Bicycle, Bridge, Bus, Car, Chimney, Crosswalk, Hydrant, Motorcycle, Other, Palm, Stair, Traffic Light)"
    ]
}
nb["cells"].append(cell)

# Cell 2: Markdown section 1
cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 1. Data Loading and Processing / Cleaning",
        "",
        "Load raw data from `data/` folder, clean and preprocess, save to `data_clean/`."
    ]
}
nb["cells"].append(cell)

# Cell 3: Code section 1
cell = {
    "cell_type": "code",
    "metadata": {},
    "source": [
        "# Import necessary libraries",
        "import os",
        "import shutil",
        "import pathlib",
        "",
        "# Define paths",
        "raw_data_dir = pathlib.Path(\"data/train_val/train_val_data\")",
        "test_data_dir = pathlib.Path(\"data/test/test_data/test\")",
        "clean_data_dir = pathlib.Path(\"data_clean\")",
        "",
        "# Create output directories if they dont exist",
        "clean_data_dir.mkdir(exist_ok=True)",
        "for cls in sorted(os.listdir(raw_data_dir)):",
        "    (clean_data_dir / cls).mkdir(exist_ok=True)",
        "",
        "# Step 1: Copy all training images to clean_data folder with class subfolders",
        "for class_name in sorted(os.listdir(raw_data_dir)):",
        "    src_class_dir = raw_data_dir / class_name",
        "    dst_class_dir = clean_data_dir / class_name",
        "",
        "    # Copy each image from source to destination",
        "    for img_file in src_class_dir.iterdir():",
        "        if img_file.is_file():",
        "            # Simple copy - no complex cleaning needed for this dataset",
        "            shutil.copy2(str(img_file), str(dst_class_dir / img_file.name))"
    ]
}
nb["cells"].append(cell)

with open("solve_captcha.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("3 cells added successfully")