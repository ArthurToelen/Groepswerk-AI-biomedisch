# Foutenanalyse van de OOF-voorspellingen: welke kankers mist het model, per ziekenhuis, en wat betekent de score
# klinisch (hoeveel goedaardige letsels moet een dermatoloog bekijken om X% van de kankers te vinden).
# Werkt enkel op OOF-voorspellingen, dus elk letsel komt van een model dat die patiënt nooit zag.
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve

from metrics import score_pauc


# Kankertype uit iddx_3 (enkel ingevuld voor maligne letsels)
def cancer_type(df):
    iddx = df["iddx_3"].fillna("").astype(str)
    out = pd.Series("benign", index=df.index)
    out[iddx.str.contains("Basal cell")] = "BCC"
    out[iddx.str.contains("Squamous cell")] = "SCC"
    out[iddx.str.contains("Melanoma in situ")] = "Melanoma in situ"
    out[iddx.str.contains("Melanoma") & ~iddx.str.contains("in situ")] = "Melanoma invasive/other"
    out[(df["target"] == 1) & (out == "benign")] = "other malignant"
    return out


# Drempel waarbij het model een fractie `tpr` van alle maligne letsels vindt
def threshold_at_tpr(y, pred, tpr):
    pos = np.sort(pred[y == 1])[::-1]
    k = int(np.ceil(tpr * len(pos))) - 1
    return pos[k]


# Per kankertype: pAUC van (die maligne letsels + alle benigne) en de sensitiviteit bij de globale drempels.
# De pAUC per type is vergelijkbaar met de globale pAUC: zelfde benigne, enkel andere positieven.
def per_cancer_type(y, pred, types, tprs=(0.8, 0.9)):
    thresholds = {t: threshold_at_tpr(y, pred, t) for t in tprs}
    rows = []
    for name in sorted(set(types[y == 1])):
        keep = (y == 0) | (types == name)
        sel = (types == name) & (y == 1)
        row = {"type": name, "n": int(sel.sum()), "pAUC": score_pauc(y[keep], pred[keep])}
        for t, thr in thresholds.items():
            row[f"sens@{int(t * 100)}%"] = float((pred[sel] >= thr).mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


# pAUC per ziekenhuis binnen dat ziekenhuis, met 95%-interval via bootstrap over patiënten
def per_center(y, pred, centers, patients, n_boot=200, min_pos=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for name in pd.unique(centers):
        idx = np.where(centers == name)[0]
        n_pos = int(y[idx].sum())
        row = {"center": name, "lesions": len(idx), "patients": len(set(patients[idx])), "malignant": n_pos}
        if n_pos >= min_pos:
            row["pAUC"] = score_pauc(y[idx], pred[idx])
            groups = pd.Series(idx).groupby(patients[idx]).apply(list).tolist()
            boot = []
            for _ in range(n_boot):
                draw = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
                if 0 < y[draw].sum() < len(draw):
                    boot.append(score_pauc(y[draw], pred[draw]))
            row["ci_2.5%"], row["ci_97.5%"] = np.percentile(boot, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("lesions", ascending=False).reset_index(drop=True)


# Klinisch werkpunt: bij een drempel die X% van de kankers vindt, hoeveel letsels en patiënten worden doorverwezen?
def operating_points(y, pred, patients, tprs=(0.8, 0.9, 0.95)):
    n_patients = len(set(patients))
    rows = []
    for t in tprs:
        thr = threshold_at_tpr(y, pred, t)
        flagged = pred >= thr
        tp = int((flagged & (y == 1)).sum())
        fp = int((flagged & (y == 0)).sum())
        rows.append({
            "sensitivity": t,
            "malignant found": tp,
            "benign flagged": fp,
            "FPR": fp / int((y == 0).sum()),
            "benign per cancer found": fp / tp,
            "flagged per 1000 lesions": 1000 * flagged.mean(),
            "patients with >=1 flag": len(set(patients[flagged])) / n_patients,
        })
    return pd.DataFrame(rows)


# Hoe verschuift de rang van elk maligne letsel tussen twee modellen (bv. zonder en met CNN), per kankertype.
# Rang als percentiel over alle letsels: 1.0 = het verdachtste letsel van de hele dataset.
def rank_shift(y, pred_a, pred_b, types):
    ra = rankdata(pred_a) / len(pred_a)
    rb = rankdata(pred_b) / len(pred_b)
    df = pd.DataFrame({"type": types[y == 1], "rank_a": ra[y == 1], "rank_b": rb[y == 1]})
    df["shift"] = df["rank_b"] - df["rank_a"]
    return df.groupby("type").agg(n=("shift", "size"), median_rank_a=("rank_a", "median"),
                                  median_rank_b=("rank_b", "median"), median_shift=("shift", "median"),
                                  frac_improved=("shift", lambda s: (s > 0).mean())).reset_index()


def plot_roc(ax, y, preds, min_tpr=0.8):
    for name, pred in preds.items():
        fpr, tpr, _ = roc_curve(y, pred)
        ax.plot(fpr, tpr, label=f"{name} (pAUC {score_pauc(y, pred):.4f})")
    ax.axhspan(min_tpr, 1.0, color="grey", alpha=0.15, label="pAUC region (TPR ≥ 0.8)")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.legend(loc="lower right", fontsize=8)
