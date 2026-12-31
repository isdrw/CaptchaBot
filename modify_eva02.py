#!/usr/bin/env python3
"""Add eva02 model support to train_advanced2.py"""

with open('train_advanced2.py', 'r') as f:
    c = f.read()

# Find the efficientnet_b2 line
idx = c.find('elif arch == "efficientnet_b2":')
print('efficientnet at', idx)

# The else is at idx + 231
else_pos = idx + 231
print('else at', else_pos)

# The eva02 block to insert before the else block (fixed f-string)
eva02_block = '''    elif arch == "eva02_base_patch14_448.mim_in22k_ft_in1k":
        model = timm.create_model("eva02_base_patch14_448.mim_in22k_ft_in1k", pretrained=True, num_classes=num_classes)
        print(f"=> Building eva02_base_patch14_448 (IMAGENET1K+IN1K)...")'''

# Insert before the else block
new_content = c[:else_pos] + eva02_block + "\n" + c[else_pos:]

with open('train_advanced2.py', 'w') as f:
    f.write(new_content)

print("Modified train_advanced2.py")