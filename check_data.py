import pathlib
import os

p = pathlib.Path("data/train_val/train_val_data")
print("Classes:", sorted([d.name for d in p.iterdir() if d.is_dir()]))
for d in p.iterdir():
    if d.is_dir():
        print(f"{d.name}: {len(list(d.iterdir()))} images")

# Also check test data
pt = pathlib.Path("data/test/test_data/test")
print(f"\nTest images: {len(list(pt.iterdir()))}")