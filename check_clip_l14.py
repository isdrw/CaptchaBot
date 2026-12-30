import open_clip
model, _, _ = open_clip.create_model_and_transforms('ViT-L-14-336', pretrained='openai')
print('Model loaded successfully')
print('Has positional_embedding:', hasattr(model.visual, 'positional_embedding'))
if hasattr(model.visual, 'positional_embedding') and model.visual.positional_embedding is not None:
    print('Positional embedding shape:', model.visual.positional_embedding.shape)
else:
    print('No positional embedding or None')
