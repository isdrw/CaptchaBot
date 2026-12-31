import sys
sys.path.insert(0, '.')
from train_advanced import build_model
import torch

class Args:
    model = 'clip:ViT-L-14-336:openai'
    freeze_epochs = 3
    unfreeze_all = True
    backbone_lr = 5e-6
    lr = 2e-4
    weight_decay = 1e-4

args = Args()
model = build_model(args, 12)

# The model's forward method returns a tuple
# Output[0] = features, Output[2] = scalar
# The head is at transformer.resblocks.11.mlp.c_proj

# Let me try calling the forward method with just images
x = torch.randn(1, 3, 336, 336)
output = model(x)
print('Output type:', type(output))
print('Output length:', len(output) if isinstance(output, tuple) else 'N/A')

for i in range(len(output)):
    o = output[i]
    if o is None:
        print(f'  [{i}]: None')
    elif hasattr(o, 'shape'):
        print(f'  [{i}]: shape={o.shape}')
    else:
        print(f'  [{i}]: scalar={o}')

# The head is at transformer.resblocks.11.mlp.c_proj
head = model.transformer.resblocks[11].mlp.c_proj
print(f'\\nHead: {head}')
print(f'Head in_features: {head.in_features}')
print(f'Head out_features: {head.out_features}')

# Apply the head to Output[0]
features = output[0]
logits = head(features)
print(f'\\nLogits from head: shape={logits.shape}')

# Also try Output[2]
print(f'\\nOutput[2]: {output[2]}')
"