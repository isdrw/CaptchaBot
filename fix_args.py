with open('train_advanced.py', 'r') as f:
    content = f.read()

# Remove the malformed new args (lines 263-274 in the original, but positions may have shifted)
# Find the section that needs fixing - it's the block from after --random-erasing to before the next parser.add_argument
# The malformed block is from line 263 to 274, followed by parser.add_argument( on line 275

# Let me reconstruct the file properly
# The original had:
# parser.add_argument(
#     "--random-erasing",
#     type=float,
#     default=0.0,
#     help="Probability of RandomErasing on training tensors (0.0=off)"
# )
# Then new parser.add_argument( blocks for the new flags

# I need to replace the malformed block with proper parser.add_argument blocks

# Find the start of the malformed block (after --random-erasing help text)
# and the end (before the next parser.add_argument)

# Strategy: replace from the "--aug-affine" line to the ")" of the last new arg
# with proper parser.add_argument blocks

old_malformed = '''    "--aug-affine", action="store_true", default=False,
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
    )'''

new_blocks = '''    parser.add_argument(
        "--aug-affine",
        action="store_true",
        default=False,
        help="Enable RandomAffine augmentation for train transforms",
    )
    parser.add_argument(
        "--aug-blur-prob",
        type=float,
        default=0.0,
        help="Probability of GaussianBlur in train transforms (0=off)",
    )
    parser.add_argument(
        "--no-hflip",
        action="store_true",
        default=False,
        help="Disable RandomHorizontalFlip in train transforms",
    )
    parser.add_argument(
        "--pad-fill",
        type=str,
        default="0,0,0",
        help="Letterbox pad r,g,b values (default: 0,0,0)",
    )'''

if old_malformed in content:
    content = content.replace(old_malformed, new_blocks)
    with open('train_advanced.py', 'w') as f:
        f.write(content)
    print("Successfully fixed argument blocks")
else:
    print("Pattern not found, attempting alternative fix")
    # Try a different approach - just remove the malformed lines and add proper blocks
    # Find and remove lines 263-274 area
    lines = content.split('\n')
    new_lines = []
    skip_until = -1
    for i, line in enumerate(lines):
        if i >= 262 and i <= 274:  # Skip the malformed block
            # But keep the parser.add_argument( that's on line 274 area
            if i == 274:  # The ")" line
                skip_until = -1
            continue
        else:
            skip_until = -1
        new_lines.append(line)
    
    with open('train_advanced.py', 'w') as f:
        f.write('\n'.join(new_lines))
    # Now add the new parser.add_argument blocks after the --random-erasing block
    # Find the position after the random-erasing help text
    print("Attempted alternative fix")