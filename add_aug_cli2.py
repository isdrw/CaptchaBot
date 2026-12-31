#!/usr/bin/env python3
"""Add augmentation ablation CLI flags to train_advanced.py"""

with open('train_advanced.py', 'r') as f:
    content = f.read()

# Simple approach: find the --random-erasing line and insert new args after it
target = '--random-erasing",\n        type=float,\n        default=0.0,\n        help="Probability of RandomErasing on training tensors (0.0=off)"'

if target in content:
    # Insert new args after this line
    new_args = '''
        "--aug-affine", action="store_true", default=False,
                        help="Enable RandomAffine augmentation for train transforms"
        ,
        "--aug-blur-prob", type=float, default=0.0,
                        help="Probability of GaussianBlur in train transforms (0=off)"
        ,
        "--no-hflip", action="store_true", default=False,
                        help="Disable RandomHorizontalFlip in train transforms"
        ,
        "--pad-fill", type=str, default="0,0,0",
                        help="Letterbox pad r,g,b values (default: 0,0,0)"'''

    insert_pos = content.find(target) + len(target)
    new_content = content[:insert_pos] + new_args + content[insert_pos:]
    with open('train_advanced.py', 'w') as f:
        f.write(new_content)
    print("Successfully added augmentation CLI flags")
else:
    print("Target pattern not found")
    # Debug: show what's around --random-erasing
    idx = content.find('--random-erasing"')
    if idx >= 0:
        print("Found --random-erasing at index", idx)
        print("Context:", repr(content[idx:idx+100]))