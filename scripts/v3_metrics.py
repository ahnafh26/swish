"""Game-held-out metrics for a fixed classifier. Scores must be make probabilities."""
import numpy as np
from sklearn.metrics import roc_auc_score


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if y.ndim != 1 or y.shape != p.shape or set(y.tolist()) != {0, 1}:
        raise ValueError("Expected aligned outcomes with both classes")
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid probabilities")
    call = p >= .5
    recall = call[y == 1].mean()
    specificity = 1 - call[y == 0].mean()
    return dict(n=len(y), in_calls=int(call.sum()), accuracy=float((call == y).mean()),
                always_out=float(1-y.mean()), make_recall=float(recall),
                balanced_accuracy=float((recall + specificity)/2),
                auc=float(roc_auc_score(y, p)), brier=float(np.mean((p-y)**2)))
