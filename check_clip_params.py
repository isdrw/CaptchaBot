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

# Print all parameter names and their requires_grad status
print('All named parameters (first 20):')
for i, (name, param) in enumerate(model.named_parameters()):
    if i >= 20:
        break
    is_head = _is_head_param(name)
    print(f'  {name}: requires_grad={param.requires_grad}, is_head={is_head}')

print()
print(f'Total params: {sum(p.numel() for p in model.parameters())}')
trainable = [p for p in model.parameters() if p.requires_grad]
print(f'Trainable params: {len(trainable)}')
