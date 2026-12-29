#!/usr/bin/env python3
"""Add convnext_base support to train_advanced.py"""
import sys

with open('train_advanced.py', 'r') as f:
    content = f.read()

# 1. Add convnext_base to the model choices
old_choices = 'choices=["scratch", "resnet18", "resnet34", "resnet50", "convnext_tiny", "efficientnet_b2"]'
new_choices = 'choices=["scratch", "resnet18", "resnet34", "resnet50", "convnext_tiny", "convnext_base", "efficientnet_b2"]'
content = content.replace(old_choices, new_choices)

# 2. Add convnext_base model building before efficientnet_b2
old_efficientnet = 'elif arch == "efficientnet_b2":'
new_efficientnet = '''elif arch == "convnext_base":
            model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT)
            in_f = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_f, num_classes)
        elif arch == "efficientnet_b2":'''
content = content.replace(old_efficientnet, new_efficientnet)

with open('train_advanced.py', 'w') as f:
    f.write(content)

print('Added convnext_base support to model choices and build function')