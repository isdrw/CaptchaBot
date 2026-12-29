import pandas as pd
import numpy as np
import os

# Check if any prediction files exist from previous runs
pred_dirs = ['prediction', 'runs/resnet50_288']
for d in pred_dirs:
    if os.path.exists(d):
        csv_path = os.path.join(d, 'captcha_predictions.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            inf_count = (df.iloc[:,1:]!=df.iloc[:,1:]).sum().sum()
            print(f'{csv_path}: shape={df.shape}, NaN={int(df.isna().sum().sum())}, Inf={int(inf_count)}')

# Check val_logits
for d in pred_dirs:
    npz_path = os.path.join(d, 'val_logits.npz')
    if os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=True)
        print(f'{npz_path}: logits shape={data["logits"].shape}, range [{float(data["logits"].min()):.4f}, {float(data["logits"].max()):.4f}]')