with open('train_advanced.py', 'r') as f:
    content = f.read()
idx = content.find('parse_args')
if idx >= 0:
    print("Found parse_args at index", idx)
    start = max(0, idx-20)
    end = min(len(content), idx+2000)
    print(content[start:end])
else:
    print('parse_args not found')