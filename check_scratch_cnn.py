import sys
sys.path.insert(0, '.')
from train_advanced import _scratch_cnn, _is_head_param
import torch

model = _scratch_cnn(12)

print('Scratch CNN model:')
print(model)
print()

# Check parameter names
print('Parameter names (first 30):')
for i, (name, param) in enumerate(model.named_parameters()):
    if i >= 30:
        break
    is_head = _is_head_param(name)
    print(f'  {name}: requires_grad={param.requires_grad}, is_head={is_head}')

print()
print(f'Total params: {sum(p.numel() for p in model.parameters())}')
trainable = [p for p in model.parameters() if p.requires_grad]
print(f'Trainable params: {len(trainable)}')

# Check the last few params
print()
print('Last 10 parameters:')
for name, param in model.named_parameters()[-10:]:
    is_head = _is_head_param(name)
    print(f'  {name}: requires_grad={param.requires_grad}, is_head={is_head}')
