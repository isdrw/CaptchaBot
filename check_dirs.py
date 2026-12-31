import os

dirs = [
    "runs/swin_b_224_bf16",
    "runs/vit_b16_384", 
    "runs/convnext_base_384",
    "runs/densenet201_384",
    "runs/clip_vit_l14_336_bf16_run10"
]

for d in dirs:
    if os.path.exists(d):
        files = os.listdir(d)
        has_val = "val_logits.npz" in files
        has_csv = "captcha_predictions.csv" in files
        print(f"{d}: EXISTS (val_logits={has_val}, csv={has_csv}) - files: {files}")
    else:
        print(f"{d}: DOES NOT EXIST")