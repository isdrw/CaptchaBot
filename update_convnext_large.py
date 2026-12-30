#!/usr/bin/env python3
"""Add convnext_large support to train_advanced.py"""
import sys

with open('train_advanced.py', 'r') as f:
    content = f.read()

# 1. Add convnext_large to the model choices (after convnext_base)
old_choices = 'choices=["scratch", "resnet18", "resnet34", "resnet50", "convnext_tiny", "convnext_base", "efficientnet_b2"]'
new_choices = 'choices=["scratch", "resnet18", "resnet34", "resnet50", "convnext_tiny", "convnext_base", "convnext_large", "efficientnet_b2"]'
content = content.replace(old_choices, new_choices)

# 2. Add convnext_large model building (after convnext_base block)
old_efficientnet_v2 = 'elif arch == "efficientnet_b2":'
new_efficientnet_v2 = '''elif arch == "convnext_large":
            model = models.convnext_large(weights=models.ConvNeXt_Large_Weights.DEFAULT)
            in_f = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_f, num_classes)
        elif arch == "efficientnet_b2":'''
content = content.replace(old_efficientnet_v2, new_efficientnet_v2)

with open('train_advanced.py', 'w') as f:
    f.write(content)

print('Added convnext_large support to model choices and build function')