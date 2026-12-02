# Tabulair model (LightGBM) op de metadata features gemaakt in features.py
# Het gaat de  features testen in combinatie met elkaar en later combineren met het beeldmodel.
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dataset import sample_negatives
from metrics import score_pauc

# Initiele startwaarden, zijn nog niet gefinetuned
LGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=6,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    verbose=-1,
)


# dataframe als numpy doorgeven, LightGBM tript em soms over tekens zoals ':' en ',' in de kolomnamen
def _x(df, cols):
    x = df[cols].astype(np.float32)
    x.columns = [f"f{i}" for i in range(len(cols))]
    return x


# Traint een paar modellen, elk op alle malgine lesions + een andere random set van benigne lesions.
# Ongeveer 100x zoveel benigne als maligne lesions, kan nog getuned worden
def train_lgbm(train_df, cols, seeds=(0, 1, 2), neg_per_pos=100, params=None):
    models = []
    for seed in seeds:
        d = sample_negatives(train_df, neg_per_pos=neg_per_pos, seed=seed)
        m = lgb.LGBMClassifier(**{**LGB_PARAMS, **(params or {})}, random_state=seed)
        m.fit(_x(d, cols), d["target"].values)
        models.append(m)
    return models


# Gemiddelde kans over al de modellen uit vorige functie
def predict_lgbm(models, df, cols):
    return np.mean([m.predict_proba(_x(df, cols))[:, 1] for m in models], axis=0)


# Out of fold voorspellingen over de hele dataaset
# Voorspelling ve model dat patient nog nooit heeft gezien
def cv_oof(df, cols, folds, extra=None, **kwargs):
    oof = np.zeros(len(df))
    fold_scores = []
    used_cols = list(cols)
    for k in np.unique(folds):
        tr = df[folds != k]
        va = df[folds == k]
        used_cols = list(cols)
        if extra is not None:
            ex = extra().fit(tr)
            tr_extra, va_extra = ex.transform(tr), ex.transform(va)
            tr = pd.concat([tr, tr_extra], axis=1)
            va = pd.concat([va, va_extra], axis=1)
            used_cols += list(tr_extra.columns)
        models = train_lgbm(tr, used_cols, **kwargs)
        pred = predict_lgbm(models, va, used_cols)
        oof[folds == k] = pred
        fold_scores.append(score_pauc(va["target"], pred))
    return oof, np.array(fold_scores), used_cols


# Voor elke set features: kruisvalidatie op train (gemiddelde ± std) en score op de validatie
def compare_feature_sets(df, folds, feature_sets, **kwargs):
    rows = []
    oofs = {}
    for name, spec in feature_sets.items():
        cols, extra = spec if isinstance(spec, tuple) else (spec, None)
        oof, scores, used = cv_oof(df, cols, folds, extra=extra, **kwargs)
        total = score_pauc(df["target"], oof)
        rows.append([name, len(used), total, scores.mean(), scores.std()])
        oofs[name] = oof
        print(f"{name:45s} {len(used):4d} features | OOF {total:.4f} | folds {scores.mean():.4f} ± {scores.std():.4f}")
    res = pd.DataFrame(rows, columns=["set", "n_features", "oof_pauc", "fold_mean", "fold_std"])
    return res, oofs

def feature_importance(models, cols):
    """Gemiddelde 'gain' importance over de modellen, in procent."""
    imp = np.mean([m.booster_.feature_importance(importance_type="gain") for m in models], axis=0)
    imp = pd.Series(imp, index=cols)
    return (100 * imp / imp.sum()).sort_values(ascending=False)
