#!/usr/bin/env python3
"""Add augmentation ablation CLI flags to train_advanced.py"""

import re

with open('train_advanced.py', 'r') as f:
    content = f.read()

# Find the position after --random-erasing argument
# Look for the pattern of the random-erasing arg and add new args after it
pattern = r'(\s+--random-erasing",\n)(\s+type=float,\n)(\s+default=0\.0,\n)(\s+help="[^"]*RandomErasing[^"]*")\)

replacement = r'''\1\2\3\4
        ,\n        "--aug-affine", action="store_true", default=False,
                        help="Enable RandomAffine augmentation for train transforms"
        ,\n        "--aug-blur-prob", type=float, default=0.0,
                        help="Probability of GaussianBlur in train transforms (0=off)"
        ,\n        "--no-hflip", action="store_true", default=False,
                        help="Disable RandomHorizontalFlip in train transforms"
        ,\n        "--pad-fill", type=str, default="0,0,0",
                        help="Letterbox pad r,g,b values (default: 0,0,0)"'''

match = re.search(pattern, content)
if match:
    # Replace the matched portion
    end_pos = match.end()
    new_content = content[:match.start()] + replacement + content[end_pos:]
    with open('train_advanced.py', 'w') as f:
        f.write(new_content)
    print("Successfully added augmentation CLI flags using regex")
else:
    print("Pattern not found, trying alternative approach")
    # Fallback: find --random-erasing and manually add after it
    idx = content.find('--random-erasing"')
    if idx >= 0:
        # Find the end of the random-erasing arg (the closing paren or next arg)
        insert_pos = idx + len('--random-erasing"')
        # Make sure we're at the right position
        new_content = content[:insert_pos] + ''',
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
                        help="Letterbox pad r,g,b values (default: 0,0,0)"
''' + content[insert_pos:]
        with open('train_advanced.py', 'w') as f:
            f.write(new_content)
        print("Added augmentation CLI flags (fallback method)")
    else:
        print("Could not find --random-erasing arg")