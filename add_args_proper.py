#!/usr/bin/env python3
"""Add augmentation CLI flags properly to train_advanced.py"""

with open('train_advanced.py', 'r') as f:
    lines = f.readlines()

# Find the line with "--random-erasing" and its closing )
# Then add new parser.add_argument blocks after it

new_blocks = [
    '    parser.add_argument(\n',
    '        "--aug-affine",\n',
    '        action="store_true",\n',
    '        default=False,\n',
    '        help="Enable RandomAffine augmentation for train transforms",\n',
    '    )',
    '    parser.add_argument(\n',
    '        "--aug-blur-prob",\n',
    '        type=float,\n',
    '        default=0.0,\n',
    '        help="Probability of GaussianBlur in train transforms (0=off)",\n',
    '    )',
    '    parser.add_argument(\n',
    '        "--no-hflip",\n',
    '        action="store_true",\n',
    '        default=False,\n',
    '        help="Disable RandomHorizontalFlip in train transforms",\n',
    '    )',
    '    parser.add_argument(\n',
    '        "--pad-fill",\n',
    '        type=str,\n',
    '        default="0,0,0",\n',
    '        help="Letterbox pad r,g,b values (default: 0,0,0)",\n',
    '    )',
]

# Find the index of the line with "--random-erasing"
insert_idx = None
for i, line in enumerate(lines):
    if '--random-erasing"' in line or '--random-erasing",' in line:
        # This is the opening line of the random-erasing arg
        # We want to add new blocks AFTER the closing ) of this arg
        # Find the closing )
        j = i + 1
        while j < len(lines) and ')' not in lines[j]:
            j += 1
        if j < len(lines):
            insert_idx = j + 1  # Insert after the closing )
            break

if insert_idx is not None:
    # Insert the new blocks at insert_idx
    new_lines = lines[:insert_idx] + new_blocks + lines[insert_idx:]
    with open('train_advanced.py', 'w') as f:
        f.write('\n'.join(new_lines))
    print(f"Added {len(new_blocks)//7} new CLI flags at line {insert_idx}")
else:
    print("Could not find --random-erasing to insert after")