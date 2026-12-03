"""Stable CPU-only production contracts shared with preflight tests."""

def production_parameter_bounds(vocab_size:int,hidden_size:int,tied:bool):
    if hidden_size!=1280 or not tied:
        raise ValueError('Production count envelope requires D=1280 and tied embeddings')
    if vocab_size<=0:
        raise ValueError('Vocabulary must be positive')
    displacement=(vocab_size-128256)*hidden_size
    return 950000000+displacement,1010000000+displacement
