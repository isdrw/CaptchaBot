with open('train_advanced.py', 'r') as f:
    content = f.read()

# Find and replace the build_transforms function's train_ops section
old_train_ops = '''    train_ops.extend([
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
    train_ops_extend = [
        transforms.RandomHorizontalFlip(p=0.5) if _use_hflip else None,
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ]
    # Filter out None values
    train_ops_extend = [t for t in train_ops_extend if t is not None]
    # Add RandomAffine if --aug-affine is set
    if args.aug_affine:
        train_ops_extend.append(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)))
    # Add GaussianBlur if --aug-blur-prob > 0
    if args.aug_blur_prob > 0.0:
        train_ops_extend.append(transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)))
    train_ops_extend.extend([
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    if args.random_erasing > 0.0:
        train_ops.append(transforms.RandomErasing(p=args.random_erasing, scale=(0.02, 0.15)))
    train_ops.extend(train_ops_extend)'''

if old_train_ops in content:
    content = content.replace(old_train_ops, new_train_ops)
    print("Modified train_ops in build_transforms")
else:
    print("Could not find old train_ops pattern")
    print("Looking for alternative...")
    # Try to find just the RandomHorizontalFlip line
    idx = content.find('transforms.RandomHorizontalFlip(p=0.5)')
    if idx >= 0:
        print("Found RandomHorizontalFlip at index", idx)
    else:
        print("RandomHorizontalFlip not found either")