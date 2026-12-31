with open('train_advanced.py', 'r') as f:
    content = f.read()

# Find the --aug-affine line and show context
idx = content.find('"aug-affine"')
# Go backwards to find the parser.add_argument(
start = idx
while start > 0 and 'parser.add_argument' not in content[start-50:start]:
    start -= 1
# Print from start to 400 chars later
print(content[start:start+400])