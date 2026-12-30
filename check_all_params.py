import sys
sys.path.insert(0, '.')
from train_advanced import build_model, _is_head_param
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

# Print ALL parameter names
print('All named parameters:')
all_names = []
for name, param in model.named_parameters():
    is_head = _is_head_param(name)
    all_names.append((name, param.requires_grad, is_head))

# Print head-related params
print('\nParameters where is_head=True:')
head_params = [(n, rg, ih) for n, rg, ih in all_names if ih]
for n, rg, ih in head_params:
    print(f'  {n}: requires_grad={rg}')

# Print the last 20 params (likely the head)
print(f'\nLast 20 parameters:')
for n, rg, ih in all_names[-20:]:
    print(f'  {n}: requires_grad={rg}, is_head={ih}')

# Count
head_count = sum(1 for _, _, ih in all_names if ih)
frozen_count = sum(1 for n, rg, _ in all_names if not rg)
trainable_count = sum(1 for n, rg, _ in all_names if rg)
print(f'\nHead params: {head_count}')
print(f'Frozen params (requires_grad=False): {frozen_count}')
print(f'Trainable params (requires_grad=True): {trainable_count}')
