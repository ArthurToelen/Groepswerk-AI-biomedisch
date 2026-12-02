# Metric van de competitie, ook nodig in main.py om de beste checkpoint te kiezen
import numpy as np
from sklearn.metrics import roc_auc_score


def score_pauc(y_true, y_pred, min_tpr=0.80):
    """Partial AUC boven 80% TPR, zoals de officiële ISIC code.

    Waarde tussen 0 en 0.2: random ~0.02, perfect = 0.2.
    """
    v_gt = np.abs(np.asarray(y_true) - 1)
    v_pred = -np.asarray(y_pred, dtype=float)
    max_fpr = abs(1 - min_tpr)
    s = roc_auc_score(v_gt, v_pred, max_fpr=max_fpr)
    return 0.5 * max_fpr ** 2 + (max_fpr - 0.5 * max_fpr ** 2) / (1.0 - 0.5) * (s - 0.5)
