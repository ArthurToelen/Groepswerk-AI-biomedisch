# Hulp-target: lesion_id als extra signaal tijdens het trainen.
# Probleem van de dataset: maar 393 maligne beelden. lesion_id is ingevuld voor ~22.000 beelden:
# letsels die een arts verdacht genoeg vond om op te volgen. Een model dat "heeft een lesion_id" voorspelt,
# leert dus van ~50x meer positieven wat een verdacht letsel is.
# lesion_id zit NIET in de testset ==> enkel als target tijdens het trainen, nooit als feature.
# Alles binnen de train-fold, net zoals de gewone target, anders lekt er info uit de validatie-fold.
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from metrics import score_pauc
from tabular import train_lgbm, predict_lgbm

AUX_TARGET = "has_lesion_id"


def add_aux_target(df):
    df = df.copy()
    df[AUX_TARGET] = df["lesion_id"].notna().astype(int)
    return df


# Zelfde LightGBM als het gewone model, maar met has_lesion_id als target.
# Veel meer positieven ==> minder benigne nodig per positief (5 i.p.v. 100) en 1 seed volstaat.
def train_aux(train_df, cols, neg_per_pos=5, seeds=(0,)):
    return train_lgbm(train_df.assign(target=train_df[AUX_TARGET].values), cols, seeds=seeds, neg_per_pos=neg_per_pos)


# OOF-voorspelling van het hulp-model: per fold trainen op has_lesion_id, voorspellen op de validatie-fold
def cv_aux_oof(df, cols, folds, **kwargs):
    oof = np.zeros(len(df))
    for k in np.unique(folds):
        tr, va = df[folds != k], df[folds == k]
        models = train_aux(tr, cols, **kwargs)
        oof[folds == k] = predict_lgbm(models, va, cols)
    return oof


# Stacking: de voorspelling van het hulp-model als extra feature voor het gewone model.
# Voor de train-rijen moet die voorspelling zelf ook "out-of-fold" zijn (anders kent het hulp-model die rijen al
# en is de feature op train te goed) ==> binnen de train-fold nog eens inner_splits folds per patiënt.
# Voor de validatie-fold: hulp-model getraind op de hele train-fold.
def cv_stacked_oof(df, cols, folds, inner_splits=3, seed=0, aux_kwargs=None, **kwargs):
    aux_kwargs = aux_kwargs or {}
    oof = np.zeros(len(df))
    fold_scores = []
    for k in np.unique(folds):
        tr, va = df[folds != k].copy(), df[folds == k].copy()

        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        aux_tr = np.zeros(len(tr))
        for i_fit, i_pred in inner.split(tr, tr[AUX_TARGET], groups=tr["patient_id"]):
            models = train_aux(tr.iloc[i_fit], cols, **aux_kwargs)
            aux_tr[i_pred] = predict_lgbm(models, tr.iloc[i_pred], cols)
        tr["aux_pred"] = aux_tr
        va["aux_pred"] = predict_lgbm(train_aux(tr, cols, **aux_kwargs), va, cols)

        used = list(cols) + ["aux_pred"]
        pred = predict_lgbm(train_lgbm(tr, used, **kwargs), va, used)
        oof[folds == k] = pred
        fold_scores.append(score_pauc(va["target"], pred))
    return oof, np.array(fold_scores)
