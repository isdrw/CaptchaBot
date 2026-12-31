import re

with open('train_advanced.py', 'r') as f:
    content = f.read()

# The pattern we're looking for - the 'else:' line that returns scratch CNN
old_text = '        else:\n            return _scratch_cnn(num_classes)'

# The new code to insert - CLIP handling before the else clause
clip_code = '''
        elif arch.startswith("clip:"):
            # Handle CLIP models: clip:ViT-B-16:openai, clip:ViT-L-14-336:openai, etc.
            import open_clip
            parts = arch.split(":")
            model_name = parts[1]  # e.g., "ViT-B-16" or "ViT-L-14-336"
            pretrained = parts[2] if len(parts) > 2 else "openai"

            try:
                model, _, transform = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
                # Replace the head for num_classes
                # Find the last Linear layer
                last_linear = None
                last_linear_name = None
                for name, module in model.named_modules():
                    if isinstance(module, nn.Linear):
                        last_linear = module
                        last_linear_name = name

                if last_linear is not None:
                    in_f = last_linear.in_features
                    # Replace the last linear layer
                    part_names = last_linear_name.split(".")
                    if len(part_names) >= 2:
                        parent_name = ".".join(part_names[:-1])
                        child_name = part_names[-1]
                        parent = dict(model.named_modules())[parent_name]
                        setattr(parent, child_name, nn.Linear(in_f, num_classes))
                    else:
                        # Top-level module
                        setattr(model, last_linear_name, nn.Linear(in_f, num_classes))

                print(f"  OpenCLIP model {model_name} ({pretrained}) loaded, head replaced for {num_classes} classes")
                return model

            except Exception as e:
                print(f"  OpenCLIP loading failed: {e}, falling back to scratch CNN")
                return _scratch_cnn(num_classes)

        else:
            return _scratch_cnn(num_classes)
'''

# Insert the CLIP code before the else clause
new_content = content.replace(old_text, clip_code)
with open('train_advanced.py', 'w') as f:
    f.write(new_content)
print('CLIP handling code added successfully')