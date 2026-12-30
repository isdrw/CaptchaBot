#!/usr/bin/env python3
"""Run CLIP ViT-B-16 training."""
import subprocess
import sys

cmd = [
    sys.executable, 'train_advanced.py',
    '--device', 'cuda',
    '--model', 'clip:ViT-B-16:openai',
    '--img-size', '224',  # 224px required by CLIP model
    '--resize-mode', 'pad',
    '--batch-size', '16',
    '--scheduler', 'cosine',
    '--epochs', '8',
    '--freeze-epochs', '2',
    '--unfreeze-all',
    '--patience', '4',
    '--lr', '2e-4',
    '--backbone-lr', '1e-5',
    '--weight-decay', '1e-4',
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