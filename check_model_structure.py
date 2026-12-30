import sys
sys.path.insert(0, '.')
from train_advanced import build_model
import torch

class Args:
    model = 'clip:ViT-B-16:openai'
    freeze_epochs = 2
    unfreeze_all = True
    backbone_lr = 1e-5
    lr = 2e-4
    weight_decay = 1e-4

args = Args()
model = build_model(args, 12)

# Print model type and structure
print(f'Model type: {type(model)}')
print(f'Model: {model}')

# Try to find the classification head
print('\nLooking for classification head...')
for name, module in model.named_modules():
    if 'classifier' in name.lower() or 'head' in name.lower() or 'fc' in name.lower():
        print(f'  {name}: {type(module)}')

# Check the final layers
print('\nModel children:')
for i, child in enumerate(model.children()):
    print(f'  {i}: {type(child).__name__} - {child}')

# Try to find the linear layer that maps to 12 classes
print('\nSearching for Linear layers:')
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        print(f'  {name}: Linear(in={module.in_features}, out={module.out_features})')
