with open('train_advanced.py', 'r') as f:
    content = f.read()

# Replace the old train ops with new ones that respect the augmentation flags
old_block = '''    train_ops.extend([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    if args.random_erasing > 0.0:
        train_ops.append(transforms.RandomErasing(p=args.random_erasing, scale=(0.02, 0.15)))'''

new_train_ops = '''    # RandomHorizontalFlip: disabled if --no-hflip is set
    _use_hflip = not args.no_hflip
    train_ops_basic = [
        transforms.RandomHorizontalFlip(p=0.5) if _use_hflip else transforms.Lambda(lambda x: x),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ]
    # Add RandomAffine if --aug-affine is set
    if args.aug_affine:
        train_ops_basic.append(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)))
    # Add GaussianBlur if --aug-blur-prob > 0
    if args.aug_blur_prob > 0.0:
        train_ops_basic.append(transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)))
    if args.random_erasing > 0.0:
        train_ops_basic.append(transforms.RandomErasing(p=args.random_erasing, scale=(0.02, 0.15)))
    train_ops.extend(train_ops_basic)'''

if old_train_ops in content:
    content = content.replace(old_train_ops, new_train_ops)
    with open('train_advanced.py', 'w') as f:
        f.write(content)
    print("Successfully fixed train_ops in build_transforms")
else:
    print("Pattern not found, trying alternative")
    # Try simpler approach - just insert after RandomHorizontalFlip
    # Find the line with RandomHorizontalFlip and insert after it
    pass
