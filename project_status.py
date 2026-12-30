#!/usr/bin/env python3
"""Project status summary."""
import pandas as pd
import numpy as np
import os
import json

print('=== PROJECT STATUS SUMMARY ===')
print()

# Check prediction file
df = pd.read_csv('prediction/captcha_predictions.csv')
print('PREDICTION FILE:')
print(f'  Shape: {df.shape}')
print(f'  NaN count: {int(df.isna().sum().sum())}')
print(f'  Inf count: {int((df.iloc[:,1:]!=df.iloc[:,1:]).sum().sum())}')
print(f'  Other mean logit: {df["Other"].mean():.4f}')
print(f'  Logit range: [{df.iloc[:,1:].min().min():.2f}, {df.iloc[:,1:].max().max():.2f}]')
print()

# Check val_logits
data = np.load('prediction/val_logits.npz', allow_pickle=True)
print('VAL LOGITS:')
print(f'  Shape: {data["logits"].shape}')
print(f'  Range: [{float(data["logits"].min()):.4f}, {float(data["logits"].max()):.4f}]')
print(f'  Class names: {len(data["class_names"])} classes')
print()

# Check logit bias JSON
try:
    with open('prediction/logit_bias_other.json', 'r') as f:
        bias = json.load(f)
    print('LOGIT BIAS JSON:')
    print(f'  {bias}')
except:
    print('  No logit_bias_other.json found')
print()

# List all output directories
print('OUTPUT DIRECTORIES:')
for d in sorted(os.listdir('runs')):
    full_path = os.path.join('runs', d)
    if os.path.isdir(full_path):
        files = os.listdir(full_path)
        print(f'  {d}: {len(files)} files')
        for f in files[:5]:
            print(f'    - {f}')
        if len(files) > 5:
            print(f'    ... and {len(files)-5} more')
print()

# Check git history
print('GIT HISTORY (last 5):')
os.system('cd /d C:\\Users\\darwi\\Documents\\Standardprojekt\\CaptchaBot && git log --oneline -5')