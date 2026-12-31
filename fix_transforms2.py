with open('train_advanced.py', 'r') as f:
    content = f.read()

# Find the old train ops block and replace it
# We'll use a simpler approach: replace specific lines

# First, let's find the exact lines we need to modify
lines = content.split('\n')

# Find the RandomHorizontalFlip line and the random_erasing check
new_lines = []
i = 0
while i < len(lines):
    line = lines[i]
    if 'transforms.RandomHorizontalFlip(p=0.5),' in line:
        # Keep this line but we'll modify behavior based on --no-hflip
        new_lines.append(line)
        i += 1
    elif 'transforms.RandomRotation(degrees=10),' in line:
        new_lines.append(line)
        i += 1
    elif 'transforms.ColorJitter' in line:
        new_lines.append(line)
        i += 1
    elif 'transforms.ToTensor(),' in line:
        new_lines.append(line)
        i += 1
    elif 'transforms.Normalize(norm_mean, norm_std),' in line:
        new_lines.append(line)
        i += 1
    elif 'if args.random_erasing > 0.0:' in line:
        # Keep the random erasing check but we'll handle it differently
        new_lines.append(line)
        i += 1
    elif 'train_ops.extend([' in line and 'transforms.RandomHorizontalFlip' not in line and 'train_ops_basic' not in line:
        # This is the start of the old train_ops.extend - skip it and add our new version
        # Skip until we find the closing ]
        indent = len(line) - len(line.lstrip())
        i += 1
        # Skip lines until we find the random_erasing check or end
        while i < len(lines) and 'random_erasing' not in lines[i] and 'train_ops_basic' not in lines[i]:
            i += 1
        # Now add our new block
        _use_hflip = False  # Will be set based on args later, but we embed the logic
        new_lines.append('    # RandomHorizontalFlip: disabled if --no-hflip is set')
        new_lines.append('    _use_hflip = not args.no_hflip')
        new_lines.append('    train_ops_basic = [')
        new_lines.append('        transforms.RandomHorizontalFlip(p=0.5) if _use_hflip else transforms.Lambda(lambda x: x),')
        new_lines.append('        transforms.RandomRotation(degrees=10),')
        new_lines.append('        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),')
        new_lines.append('        transforms.ToTensor(),')
        new_lines.append('        transforms.Normalize(norm_mean, norm_std),')
        new_lines.append('    ]')
        # Add RandomAffine if --aug-affine
        new_lines.append('    if args.aug_affine:')
        new_lines.append('        train_ops_basic.append(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)))')
        # Add GaussianBlur if --aug-blur-prob > 0
        new_lines.append('    if args.aug_blur_prob > 0.0:')
        new_lines.append('        train_ops_basic.append(transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)))')
        # Random erasing
        new_lines.append('    if args.random_erasing > 0.0:')
        new_lines.append('        train_ops_basic.append(transforms.RandomErasing(p=args.random_erasing, scale=(0.02, 0.15)))')
        new_lines.append('train_ops.extend(train_ops_basic)')
        # Now skip the old lines until we're past them
        while i < len(lines) and 'train_ops.extend([' not in lines[i] and 'if args.random_erasing' not in lines[i]:
            i += 1
        continue
    i += 1

with open('train_advanced.py', 'w') as f:
    f.write('\n'.join(new_lines))
print("Attempted to fix transforms")