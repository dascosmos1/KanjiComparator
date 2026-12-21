"""Checkpoint I/O and the similarity score shown to users."""
import torch
import torch.nn.functional as F


def save_checkpoint(path, model, **meta):
    """Save weights plus metadata (preprocess mode, calibrated threshold, metrics...)."""
    torch.save({'state_dict': model.state_dict(), 'meta': meta}, path)


def load_checkpoint(path, device):
    """Return (state_dict, meta). Old checkpoints (bare state_dict) get preprocess='legacy'."""
    obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and 'state_dict' in obj:
        return obj['state_dict'], obj.get('meta', {})
    return obj, {'preprocess': 'legacy'}


def similarity_score(output1, output2):
    distance = F.pairwise_distance(output1, output2)
    score = 1 / (1 + distance)  # higher = more similar
    return score.item()

