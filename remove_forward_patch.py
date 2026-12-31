with open('train_advanced.py', 'r') as f:
    content = f.read()

# Find and remove the forward-patching code
# The section to remove starts at 'original_forward = model.forward' 
# and ends at the line 'model.forward = make_forward(model, num_classes, original_forward).__get__(model, type(model))'

marker1 = 'original_forward = model.forward'
marker2 = 'model.forward = make_forward(model, num_classes, original_forward).__get__(model, type(model))'

pos1 = content.find(marker1)
pos2 = content.find(marker2, pos1)

if pos1 >= 0 and pos2 > pos1:
    # Remove from marker1 to marker2+len(marker2)
    new_content = content[:pos1] + content[pos2 + len(marker2):]
    with open('train_advanced.py', 'w') as f:
        f.write(new_content)
    print('Forward-patching code removed successfully')
    # Verify
    check1 = 'original_forward = model.forward' in new_content
    check2 = 'model.forward = make_forward' in new_content
    print(f'check1 (still has marker1): {check1}')
    print(f'check2 (still has marker2): {check2}')
else:
    print('Markers not found')
    print(f'pos1: {pos1}, pos2: {pos2}')