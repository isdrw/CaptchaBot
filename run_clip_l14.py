#!/usr/bin/env python3
"""Run CLIP ViT-L-14-336:openai training."""
import subprocess
import sys

cmd = [
    sys.executable, 'train_advanced.py',
    '--device', 'cuda',
    '--model', 'clip:ViT-L-14-336:openai',
    '--img-size', '336',
    '--resize-mode', 'pad',
    '--batch-size', '6',
    '--scheduler', 'cosine',
    '--epochs', '8',
    '--freeze-epochs', '3',
    '--unfreeze-all',
    '--patience', '4',
    '--lr', '2e-4',
    '--backbone-lr', '6e-6',
    '--weight-decay', '1e-4',
    '--weight-power', '0.25',
    '--label-smoothing', '0.05',
    '--tta-hflip',
    '--save-checkpoint',
    '--output-dir', 'runs/clip_vit_l14_336',
]

result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
print('STDOUT:', result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
print('STDERR:', result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)
print('Return code:', result.returncode)
