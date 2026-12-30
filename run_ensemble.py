#!/usr/bin/env python3
"""Run ensemble without new training."""
import subprocess
import sys

cmd = [
    sys.executable, 'train_advanced.py',
    '--ensemble-only',
    '--ensemble-dirs', 'runs/vit_b16_384', 'runs/convnext_base_384',
    '--ensemble-mode', 'val_acc',
    '--ensemble-temp-scale',
    '--output-dir', 'runs/ensemble_vit_convnext',
]

result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
print('STDOUT:', result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
print('STDERR:', result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)
print('Return code:', result.returncode)