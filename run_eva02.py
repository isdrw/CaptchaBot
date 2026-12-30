#!/usr/bin/env python3
"""Run eva02_base training with specified configuration."""
import subprocess
import sys

cmd = [
    sys.executable, 'train_advanced.py',
    '--data-dir', 'data/train_val/train_val_data',
    '--test-dir', 'data/test/test_data/test',
    '--output-dir', 'runs/eva02_base_448',
    '--save-checkpoint',
    '--epochs', '8',
    '--model', 'eva02_base_patch14_448.mim_in22k_ft_in1k',
    '--img-size', '448',
    '--resize-mode', 'pad',
    '--scheduler', 'cosine',
    '--freeze-epochs', '1',
    '--unfreeze-all',
    '--patience', '4',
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