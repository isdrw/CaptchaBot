with open('train_advanced.py', 'r') as f:
    lines = f.readlines()
for i, line in enumerate(lines):
    stripped = line.strip()
    if stripped.startswith('--') and i < 180:
        print(f'{i+1}: {stripped[:150]}')