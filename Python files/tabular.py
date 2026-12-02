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
    return df[cols].values.astype(np.float32)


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


# de partial AUC score per fold, folds gesplits per patient
def cv_pauc(df, cols, n_splits=5, seed=42, **kwargs):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr_idx, va_idx in sgkf.split(df, df["target"], groups=df["patient_id"]):
        tr, va = df.iloc[tr_idx], df.iloc[va_idx]
        models = train_lgbm(tr, cols, **kwargs)
        scores.append(score_pauc(va["target"], predict_lgbm(models, va, cols)))
    return np.array(scores)


# Voor elke set features: kruisvalidatie op train (gemiddelde ± std) en score op de validatie
def compare_feature_sets(train_df, val_df, feature_sets, **kwargs):
    rows = []
    for name, cols in feature_sets.items():
        cv = cv_pauc(train_df, cols, **kwargs)
        models = train_lgbm(train_df, cols, **kwargs)
        val = score_pauc(val_df["target"], predict_lgbm(models, val_df, cols))
        rows.append([name, len(cols), cv.mean(), cv.std(), val])
        print(f"{name:40s} {len(cols):4d} features | CV {cv.mean():.4f} ± {cv.std():.4f} | val {val:.4f}")
    return pd.DataFrame(rows, columns=["set", "n_features", "cv_pauc", "cv_std", "val_pauc"])


def feature_importance(models, cols):
    """Gemiddelde 'gain' importance over de modellen, in procent."""
    imp = np.mean([m.booster_.feature_importance(importance_type="gain") for m in models], axis=0)
    imp = pd.Series(imp, index=cols)
    return (100 * imp / imp.sum()).sort_values(ascending=False)
