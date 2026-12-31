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
model.train()

x = torch.randn(1, 3, 336, 336)
output = model(x)
print('Output type:', type(output))
print('Output length:', len(output) if isinstance(output, tuple) else 'N/A')

for i in range(len(output)):
    o = output[i]
    if o is None:
        print('  [' + str(i) + ']: None')
    elif hasattr(o, 'shape'):
        print('  [' + str(i) + ']: shape=' + str(o.shape))
    else:
        print('  [' + str(i) + ']: scalar=' + str(o))

# The head is at transformer.resblocks.11.mlp.c_proj
head = model.transformer.resblocks[11].mlp.c_proj
print('\\nHead: ' + str(head))
print('Head in_features: ' + str(head.in_features))
print('Head out_features: ' + str(head.out_features))

# Apply head to features
features = output[0]
logits = head(features)
print('\\nLogits from head: shape=' + str(logits.shape))

# Also try output[2]
o2 = output[2]
print('\\nOutput[2]: shape=' + str(o2.shape if o2 is not None and hasattr(o2, 'shape') else 'None') + ', value=' + str(o2))
"