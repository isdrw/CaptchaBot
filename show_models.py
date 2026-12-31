with open('train_advanced.py', 'r') as f:
    content = f.read()
idx = content.find('def build_model')
if idx >= 0:
    with open('models_section.txt', 'w') as f:
        f.write(content[idx:idx+5000])
    print("Written models section")
else:
    print("build_model not found")