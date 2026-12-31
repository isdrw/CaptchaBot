import os
import json
import numpy as np
import pandas as pd

runs = [
    'base',
    'erasing', 
    'geom_blur',
    'no_hflip_erasing'
]

for run in runs:
    path = f'runs/aug_ablation_r50/{run}'
    print(f"\n=== {run} ===")
    
    # Check val_logits.npz
    try:
        data = np.load(f'{path}/val_logits.npz')
        logits = data['logits']
        targets = data['targets']
        class_names = [str(c) for c in data['class_names']]
        print(f"  Logits shape: {logits.shape}")
        print(f"  NaN count: {np.isnan(logits).sum()}")
        print(f"  Inf count: {np.isinf(logits).sum()}")
        print(f"  Logits range: {logits.min():.4f} - {logits.max():.4f}")
    except Exception as e:
        print(f"  Error loading val_logits: {e}")
    
    # Check predictions CSV
    try:
        df = pd.read_csv(f'{path}/captcha_predictions.csv')
        print(f"  CSV shape: {df.shape}")
        print(f"  NaN count: {df.isna().sum().sum()}")
        print(f"  Inf count: {(df.iloc[:,1:]!=df.iloc[:,1:]).sum().sum()}")
    except Exception as e:
        print(f"  Error loading CSV: {e}")
    
    # Read run_config.json
    try:
        with open(f'{path}/run_config.json') as f:
            config = json.load(f)
        print(f"  Epochs: {config.get('epochs')}")
        print(f"  LR: {config.get('lr')}")
        print(f"  Random erasing: {config.get('random_erasing')}")
        print(f"  TTA hflip: {config.get('tta_hflip')}")
    except Exception as e:
        print(f"  Error reading config: {e}")