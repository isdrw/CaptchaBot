#!/usr/bin/env python3
"""Run convnext_large training with specified configuration and longer timeout."""
import subprocess
import sys

cmd = [
    sys.executable, 'train_advanced.py',
    '--data-dir', 'data/train_val/train_val_data',
    '--test-dir', 'data/test/test_data/test',
    '--output-dir', 'runs/convnext_large_384',
    '--model', 'convnext_large',
    '--img-size', '384',
    '--resize-mode', 'pad',
    '--scheduler', 'cosine',
    '--epochs', '16',
    '--freeze-epochs', '3',
    '--unfreeze-layer3',
    '--patience', '6',
    '--lr', '0.0002',
    '--backbone-lr', '1.5e-05',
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

result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
print('STDOUT:', result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
print('STDERR:', result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)
print('Return code:', result.returncode)