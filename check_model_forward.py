import sys
sys.path.insert(0, '.')
from train_advanced import build_model
import torch
import torch.nn as nn

class Args:
    model = 'clip:ViT-L-14-336:openai'
    freeze_epochs = 3
    unfreeze_all = True
    backbone_lr = 5e-6
    lr = 2e-4
    weight_decay = 1e-4

args = Args()
model = build_model(args, 12)
model.train()

# Check what the model returns
x = torch.randn(2, 3, 336, 336)
with torch.enable_grad():
    try:
        output = model(x)
        print('Output type:', type(output))
        print('Output shape:', output.shape if hasattr(output, 'shape') else 'N/A')
        if isinstance(output, tuple):
            print('Output tuple length:', len(output))
            for i, o in enumerate(output):
                print(f'  Output[{i}]: type={type(o)}, shape={o.shape if hasattr(o, "shape") else "N/A"}')
    except Exception as e:
        print(f'Error: {e}')
"