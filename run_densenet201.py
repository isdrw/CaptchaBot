#!/usr/bin/env python3
"""Run densenet201 training with specified configuration."""
import subprocess
import sys

cmd = [
    sys.executable, 'train_advanced.py',
    '--data-dir', 'data/train_val/train_val_data',
    '--test-dir', 'data/test/test_data/test',
    '--output-dir', 'runs/densenet201_288',
    '--save-checkpoint',
    '--epochs', '8',
    '--model', 'densenet201',
    '--img-size', '384',
    '--resize-mode', 'pad',
    '--scheduler', 'cosine',
    '--freeze-epochs', '2',
    '--unfreeze-all',
    '--patience', '5',
    '--lr', '0.0003',
    '--backbone-lr', '3e-05',
    '--weight-decay', '0.0001',
    '--tta-hflip',
    '--val-tta-hflip',
    '--weight-power', '0.25',
    '--label-smoothing', '0.05',
    '--mixup-alpha', '0.0',
    '--mixup-stop-frac', '0.85',
    '--random-erasing', '0.0',
    '--logit-bias-json', 'null',
]

result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
print('STDOUT:', result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
print('STDERR:', result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)
print('Return code:', result.returncode)