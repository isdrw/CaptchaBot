with open('train_advanced.py', 'r') as f:
    content = f.read()

# Find the --random-erasing line and add new args after it
target = "--random-erasing\",\n        type=float,\n        default=0.0,\n        help=\"Probability of RandomErasing (0=off)\""
replacement = '''--random-erasing\",\n        type=float,\n        default=0.0,\n        help=\"Probability of RandomErasing (0=off)\"\n        ,\n        \"--aug-affine\", action=\"store_true\", default=False,\n                        help=\"Enable RandomAffine augmentation for train transforms\"\n        ,\n        \"--aug-blur-prob\", type=float, default=0.0,\n                        help=\"Probability of GaussianBlur in train transforms (0=off)\"\n        ,\n        \"--no-hflip\", action=\"store_true\", default=False,\n                        help=\"Disable RandomHorizontalFlip in train transforms\"\n        ,\n        \"--pad-fill\", type=str, default=\"0,0,0\",\n                        help=\"Letterbox pad r,g,b values (default: 0,0,0)\"'''

if target in content:
    content = content.replace(target, replacement)
    with open('train_advanced.py', 'w') as f:
        f.write(content)
    print("Successfully added augmentation flags")
else:
    print("Target pattern not found")
    # Try to find what's there
    idx = content.find("--random-erasing")
    print("Found at index:", idx)
    print("Context around it:")
    print(repr(content[idx:idx+150]))