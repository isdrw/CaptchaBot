with open('train_advanced.py', 'r') as f:
    content = f.read()
idx = content.find('parse_args')
# Get lines from parse_args onwards
part = content[idx:]
# Find the next major function
next_def = part.find('\ndef ')
if next_def >= 0:
    part = part[:next_def]
print(part[2000:5000])