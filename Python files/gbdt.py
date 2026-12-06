# Extra boommodellen naast LightGBM (tabular.py), om ze daarna te combineren.
# tabular.py blijft ongewijzigd: we hergebruiken enkel de hulpfuncties van daar.
import numpy as np
import xgboost as xgb
from scipy.stats import rankdata

from dataset import sample_negatives
from metrics import score_pauc
from tabular import _x

# Startwaarden zo dicht mogelijk bij LGB_PARAMS in tabular.py,
# zodat een verschil in score van het model komt en niet van andere instellingen
XGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=1,
    subsample=0.8,
    colsample_bytree=0.5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
)


def _x_xgb(df, cols):
    # XGBoost aanvaardt NaN, maar geen +/- oneindig
    return _x(df, cols).replace([np.inf, -np.inf], np.nan)


# Zelfde aanpak als train_lgbm: per seed alle maligne + 100x zoveel random benigne beelden
def train_xgb(train_df, cols, seeds=(0, 1, 2), neg_per_pos=100, params=None):
    models = []
    for seed in seeds:
        d = sample_negatives(train_df, neg_per_pos=neg_per_pos, seed=seed)
        m = xgb.XGBClassifier(**{**XGB_PARAMS, **(params or {})}, random_state=seed)
        m.fit(_x_xgb(d, cols), d["target"].values)
        models.append(m)
    return models


# Gemiddelde kans over de modellen
def predict_xgb(models, df, cols):
    return np.mean([m.predict_proba(_x_xgb(df, cols))[:, 1] for m in models], axis=0)


# Zelfde als cv_oof in tabular.py, maar je geeft zelf mee welk model getraind wordt
def cv_oof_model(df, cols, folds, train_fn, predict_fn, **kwargs):
    oof = np.zeros(len(df))
    fold_scores = []
    for k in np.unique(folds):
        tr = df[folds != k]
        va = df[folds == k]
        models = train_fn(tr, cols, **kwargs)
        pred = predict_fn(models, va, cols)
        oof[folds == k] = pred
        fold_scores.append(score_pauc(va["target"], pred))
    return oof, np.array(fold_scores)


# Voorspellingen van verschillende modellen combineren via hun rangorde.
# pAUC kijkt enkel naar de volgorde, en de kansen van verschillende modellen staan op een andere schaal.
def rank_blend(preds, weights=None):
    ranks = [rankdata(p) / len(p) for p in preds]
    return np.average(ranks, axis=0, weights=weights)
