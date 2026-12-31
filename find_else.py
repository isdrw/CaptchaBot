#!/usr/bin/env python3
with open('train_advanced.py', 'r') as f:
    c = f.read()

idx = c.find('elif arch == "efficientnet_b2":')
print('efficientnet at', idx)

# Find 'else:' after efficientnet
chunk = c[idx:idx+500]
pos = chunk.find('else:')
if pos >= 0:
    print('else found at relative position', pos)
    print('Context:', repr(chunk[pos:pos+50]))
else:
    print('else not found in chunk')
    # Search broader for the pattern
    import re
    matches = list(re.finditer(r'else:', c[idx:idx+500]))
    for m in matches:
        print('else at relative', m.start(), ':', repr(c[idx+m.start():idx+m.start()+30]))