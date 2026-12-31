with open('train_advanced.py', 'r') as f:
    content = f.read()

# Find the --aug-affine line and show context
idx = content.find('\"--aug-affine\"')
if idx >= 0:
    print("Found --aug-affine at index", idx)
    print(content[max(0,idx-100):idx+200])
else:
    print("--aug-affine not found")
    
# Also check --aug-blur-prob
idx2 = content.find('\"--aug-blur-prob\"')
if idx2 >= 0:
    print("--aug-blur-prob found at index", idx2)
    print(content[max(0,idx2-100):idx2+200])
else:
    print("--aug-blur-prob not found")
    
# And --no-hflip
idx3 = content.find('\"--no-hflip\"')
if idx3 >= 0:
    print("--no-hflip found at index", idx3)
    print(content[max(0,idx3-100):idx3+200])
else:
    print("--no-hflip not found")
    
# And --pad-fill
idx4 = content.find('\"--pad-fill\"')
if idx4 >= 4:
    print("--pad-fill found at index", idx4)
    print(content[max(0,idx4-100):idx4+200])
else:
    print("--pad-fill not found")