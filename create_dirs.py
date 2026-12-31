import os
dirs = [
    'runs/aug_ablation_r50/base',
    'runs/aug_ablation_r50/erasing', 
    'runs/aug_ablation_r50/geom_blur',
    'runs/aug_ablation_r50/no_hflip_erasing'
]
for d in dirs:
    os.makedirs(d, exist_ok=True)
    print(f"Created: {d}")