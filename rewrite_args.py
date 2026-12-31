#!/usr/bin/env python3
"""Properly add augmentation CLI flags to train_advanced.py"""

with open('train_advanced.py', 'r') as f:
    lines = f.readlines()

# Find the --random-erasing arg block and add new args after it
# The original format has each parser.add_argument() as a separate block
# The --random-erasing is at lines 258-262 (inside parser.add_argument( ... ))

# I need to:
# 1. Keep the --random-erasing block as-is
# 2. Add new parser.add_argument() blocks for the 4 new flags after it

# Let me find the exact structure
# Look for the --random-erasing line and the closing ) of its block
output_lines = []
i = 0
while i < len(lines):
    line = lines[i]
    output_lines.append(line)
    
    # If we find the --random-erasing arg, add the new flags after it
    if '--random-erasing"' in line or '--random-erasing",' in line:
        # Skip just this line, we'll add the new blocks after
        i += 1
        # Add the new parser.add_argument blocks
        new_blocks = [
            '    parser.add_argument(',
            '        "--aug-affine",',
            '        action="store_true",',
            '        default=False,',
            '        help="Enable RandomAffine augmentation for train transforms",',
            '    )',
            '    parser.add_argument(',
            '        "--aug-blur-prob",',
            '        type=float,',
            '        default=0.0,',
            '        help="Probability of GaussianBlur in train transforms (0=off)",',
            '    )',
            '    parser.add_argument(',
            '        "--no-hflip",',
            '        action="store_true",',
            '        default=False,',
            '        help="Disable RandomHorizontalFlip in train transforms",',
            '    )',
            '    parser.add_argument(',
            '        "--pad-fill",',
            '        type=str,',
            '        default="0,0,0",',
            '        help="Letterbox pad r,g,b values (default: 0,0,0)",',
            '    )',
        ]
        for nb in new_blocks:
            output_lines.append(nb)
    i += 1

with open('train_advanced.py', 'w') as f:
    f.write('\n'.join(output_lines))
print("Attempted to add augmentation flags")