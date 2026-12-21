import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve


@torch.no_grad()
def run_inference(model, loader, device, criterion=None):
    """Return (distances, labels, mean_loss) over a pairs loader."""
    model.eval()
    dists, labels, total_loss = [], [], 0.0
    for img1, img2, label in loader:
        img1, img2, label = img1.to(device), img2.to(device), label.to(device)
        out1, out2 = model(img1, img2)
        if criterion is not None:
            total_loss += criterion(out1, out2, label).item()
        dists.append(F.pairwise_distance(out1, out2).cpu().numpy())
        labels.append(label.cpu().numpy())
    loss = total_loss / max(len(loader), 1) if criterion is not None else float('nan')
    return np.concatenate(dists), np.concatenate(labels).astype(int), loss


def youden_threshold(labels, distances):
    """Distance threshold maximising TPR - FPR (accept if distance < threshold)."""
    fpr, tpr, thr = roc_curve(labels, -distances)
    i = int(np.argmax(tpr - fpr))
    return float(-thr[i])


def threshold_at_fpr(labels, distances, max_fpr):
    """Largest distance threshold whose FPR stays <= max_fpr."""
    fpr, tpr, thr = roc_curve(labels, -distances)
    ok = np.nonzero(fpr <= max_fpr)[0]
    return float(-thr[ok[-1]])


def summarize(distances, labels, threshold, kinds=None):
    """Metrics at a fixed distance threshold. `kinds` ('pos'/'hard'/'random') adds per-kind FPR."""
    distances = np.asarray(distances)
    labels = np.asarray(labels)
    accepted = distances < threshold
    pos, neg = labels == 1, labels == 0
    out = {
        'pairs': int(len(labels)),
        'auc': float(roc_auc_score(labels, -distances)) if pos.any() and neg.any() else float('nan'),
        'threshold': float(threshold),
        'tpr': float(accepted[pos].mean()) if pos.any() else float('nan'),
        'fpr': float(accepted[neg].mean()) if neg.any() else float('nan'),
        'accuracy': float((accepted == pos).mean()),
        'mean_dist_pos': float(distances[pos].mean()) if pos.any() else float('nan'),
        'mean_dist_neg': float(distances[neg].mean()) if neg.any() else float('nan'),
    }
    if kinds is not None:
        kinds = np.asarray(kinds)
        for kind in ('hard', 'random'):
            m = kinds == kind
            if m.any():
                out[f'fpr_{kind}'] = float(accepted[m].mean())
                out[f'auc_{kind}'] = float(roc_auc_score(labels[pos | m], -distances[pos | m]))
    return out


def format_summary(name, s):
    parts = [f'AUC {s["auc"]:.4f}', f'TPR {s["tpr"]:.3f}', f'FPR {s["fpr"]:.3f}']
    if 'fpr_hard' in s:
        parts.append(f'FPR hard {s["fpr_hard"]:.3f} (AUC hard {s["auc_hard"]:.4f})')
    if 'fpr_random' in s:
        parts.append(f'FPR random {s["fpr_random"]:.3f}')
    return f'  {name:<11} ' + ' | '.join(parts) + f'  @ dist<{s["threshold"]:.3f}  ({s["pairs"]} pairs)'
