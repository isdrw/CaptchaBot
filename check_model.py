import sys
sys.path.insert(0, '.')
from train_advanced import build_model
import torch

class Args:
    model = 'clip:ViT-L-14-336:openai'
    freeze_epochs = 3
    unfreeze_all = True
    backbone_lr = 6e-6
    lr = 2e-4
    weight_decay = 1e-4

args = Args()
model = build_model(args, 12)

# Print model type and structure
print(f'Model type: {type(model)}')
print()

# Print first 15 named modules
print('Named modules (first 15):')
for i, (name, module) in enumerate(model.named_modules()):
    if i >= 15:
        break
    print(f'  {name}: {type(module).__name__}')

# Print all parameters and their requires_grad
print()
print('Parameters where requires_grad=True:')
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f'  {name}')

print()
print(f'Total params: {sum(p.numel() for p in model.parameters())}')
trainable = [p for p in model.parameters() if p.requires_grad]
print(f'Trainable params: {len(trainable)}')
