#!/usr/bin/env python3
"""Add eva02 model support to train_advanced.py -> train_advanced2.py"""

with open('train_advanced.py', 'r') as f:
    c = f.read()

# Find the efficientnet_b2 model block
idx = c.find('elif arch == "efficientnet_b2":')

# The else block starts at idx + 231 (from previous analysis)
else_pos = idx + 231

# The eva02 block to insert before the else block
eva02_block = '''
    elif arch == "eva02_base_patch14_448.mim_in22k_ft_in1k":
        model = timm.create_model("eva02_base_patch14_448.mim_in22k_ft_in1k", pretrained=True, num_classes=num_classes)
        print(f"=> Building eva02_base_patch14_448 (IMAGENET1K+IN1K)...")'''

# Insert before the else block
new_content = c[:else_pos] + eva02_block + "\n" + c[else_pos:]

with open('train_advanced2.py', 'w') as f:
    f.write(new_content)

print("Created train_advanced2.py with eva02 support")