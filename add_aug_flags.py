# This script adds augmentation ablation flags to train_advanced.py
# Run it after making a backup

with open('train_advanced.py', 'r') as f:
    content = f.read()

# 1. Add CLI flags after the existing augmentation-related args
# Find the --random-erasing line and add new args after it
old_random_erase = '    parser.add_argument("--random-erasing", type=float, default=0.0,\n                        help="Random erasing probability (0=off)")\n'

new_random_erase = '''    parser.add_argument("--random-erasing", type=float, default=0.0,\n                        help="Random erasing probability (0=off)")\n    parser.add_argument("--aug-affine", action="store_true", default=False,\n                        help="Enable RandomAffine augmentation for train transforms")\n    parser.add_argument("--aug-blur-prob", type=float, default=0.0,\n                        help="Probability of GaussianBlur in train transforms (0=off)")\n    parser.add_argument("--no-hflip", action="store_true", default=False,\n                        help="Disable RandomHorizontalFlip in train transforms")\n    parser.add_argument("--pad-fill", type=str, default="0,0,0",\n                        help="Letterbox pad r,g,b values (default: 0,0,0)")'''

if old_random_erase in content:
    content = content.replace(old_random_erase, new_random_erase)
    print("Added augmentation CLI flags")
else:
    print("Could find random-erasing arg pattern, trying alternative")
    # Try to find just the random-erasing line
    if '--random-erasing"' in content:
        idx = content.find('--random-erasing"')
        # Insert after this line
        insert_pos = idx + len('--random-erasing"')
        new_line = '    parser.add_argument("--aug-affine", action="store_true", default=False,\n                        help="Enable RandomAffine augmentation for train transforms")\n'
        new_line += '    parser.add_argument("--aug-blur-prob", type=float, default=0.0,\n                        help="Probability of GaussianBlur in train transforms (0=off)")\n'
        new_line += '    parser.add_argument("--no-hflip", action="store_true", default=False,\n                        help="Disable RandomHorizontalFlip in train transforms")\n'
        new_line += '    parser.add_argument("--pad-fill", type=str, default="0,0,0",\n                        help="Letterbox pad r,g,b values (default: 0,0,0)")\n'
        content = content[:insert_pos] + new_line + content[insert_pos:]
        print("Added augmentation CLI flags (alternative method)")
    else:
        print("Could not find random-erasing arg")

# 2. Now modify the build_transforms function to use these flags
# Find the build_transforms function and modify it
# Look for the RandomHorizontalFlip line
old_transform_section = '''    train_transform = [
        resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    ]'''

# Actually, let me find the train_transform definition
print("Checking transform section...")
# Print lines around the train_transform
for i, line in enumerate(content.split('\n')[1:300], 1):
    if 'train_transform' in line.lower():
        print(f'Line {i}: {line[:100]}')
        # Print 20 lines after
        for j in range(i, min(i+20, len(content.split('\n')))):
            print(f'  {j}: {content.split(chr(10))[j][:100]}')
        break

PYEOF