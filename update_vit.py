#!/usr/bin/env python3
"""Add vit_b_16 support to train_advanced.py"""
import sys

with open('train_advanced.py', 'r') as f:
    content = f.read()

# 1. Add vit_b_16 to the model choices (after efficientnet_b2)
old_choices = 'choices=["scratch", "resnet18", "resnet34", "resnet50", "convnext_tiny", "convnext_base", "convnext_large", "efficientnet_b2"]'
new_choices = 'choices=["scratch", "resnet18", "resnet34", "resnet50", "convnext_tiny", "convnext_base", "convnext_large", "efficientnet_b2", "vit_b_16"]'
content = content.replace(old_choices, new_choices)

# 2. Add vit_b_16 model building (after efficientnet_b2 block)
# Use models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1 since models is imported from torchvision
old_efficientnet_final = 'elif arch == "efficientnet_b2":'
new_efficientnet_final = '''elif arch == "vit_b_16":
            model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1, num_classes=num_classes)
        elif arch == "efficientnet_b2":'''
content = content.replace(old_efficientnet_final, new_efficientnet_final)

with open('train_advanced.py', 'w') as f:
    f.write(content)

print('Added vit_b_16 support to model choices and build function')