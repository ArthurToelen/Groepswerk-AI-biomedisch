# Nieuwe file, hierin de features extracten van de metadata 
# In totaal ongeveer 140 mogelijke features, enkele later selecteren

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import PCA

# de numerieke kolommen die zowel in train als in test zitten
NUM_COLS = [
    "age_approx", "clin_size_long_diam_mm",
    "tbp_lv_A", "tbp_lv_Aext", "tbp_lv_B", "tbp_lv_Bext", "tbp_lv_C", "tbp_lv_Cext",
    "tbp_lv_H", "tbp_lv_Hext", "tbp_lv_L", "tbp_lv_Lext",
    "tbp_lv_areaMM2", "tbp_lv_area_perim_ratio", "tbp_lv_color_std_mean",
    "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL", "tbp_lv_deltaLB", "tbp_lv_deltaLBnorm",
    "tbp_lv_eccentricity", "tbp_lv_minorAxisMM", "tbp_lv_nevi_confidence",
    "tbp_lv_norm_border", "tbp_lv_norm_color", "tbp_lv_perimeterMM",
    "tbp_lv_radial_color_std_max", "tbp_lv_stdL", "tbp_lv_stdLExt",
    "tbp_lv_symm_2axis", "tbp_lv_symm_2axis_angle", "tbp_lv_x", "tbp_lv_y", "tbp_lv_z",
]

# image_type en copyright_license zijn overal hetzelfde dus die laten we weg
CAT_COLS = ["sex", "anatom_site_general", "tbp_tile_type",
            "tbp_lv_location", "tbp_lv_location_simple", "attribution"]

# deze hebben geen zin om binnen een patiënt te normaliseren
NO_PATIENT_NORM = ["age_approx", "tbp_lv_x", "tbp_lv_y", "tbp_lv_z", "tbp_lv_symm_2axis_angle"]

EPS = 1e-6


def add_lesion_features(df):
    df = df.copy()

    # features omtrent de vorm van de lesions
    df["lesion_size_ratio"] = df["tbp_lv_minorAxisMM"] / (df["clin_size_long_diam_mm"] + EPS)
    df["lesion_shape_index"] = df["tbp_lv_areaMM2"] / (df["tbp_lv_perimeterMM"] ** 2 + EPS)
    df["perimeter_area_ratio"] = df["tbp_lv_perimeterMM"] / (df["tbp_lv_areaMM2"] + EPS)
    df["log_area"] = np.log1p(df["tbp_lv_areaMM2"])
    df["log_size"] = np.log1p(df["clin_size_long_diam_mm"])
    df["border_complexity"] = df["tbp_lv_norm_border"] + df["tbp_lv_symm_2axis"]

    # features omtrent de kleur van de lesions: contrast tussen letsel en de huid errond
    df["hue_contrast"] = (df["tbp_lv_H"] - df["tbp_lv_Hext"]).abs()
    df["luminance_contrast"] = df["tbp_lv_deltaL"].abs()
    df["color_diff"] = np.sqrt(df["tbp_lv_deltaA"] ** 2 + df["tbp_lv_deltaB"] ** 2 + df["tbp_lv_deltaL"] ** 2)
    df["color_uniformity"] = df["tbp_lv_color_std_mean"] / (df["tbp_lv_radial_color_std_max"] + EPS)
    df["visibility"] = df["tbp_lv_deltaLBnorm"] + df["tbp_lv_norm_color"]

    # combinaties van enkele features diei gebruitk worden om de zien of het letsel verdacht is
    df["severity_index"] = (df["tbp_lv_norm_border"] + df["tbp_lv_norm_color"] + df["tbp_lv_eccentricity"]) / 3
    df["abcd_score"] = df["tbp_lv_symm_2axis"] + df["tbp_lv_norm_border"] + df["tbp_lv_norm_color"] + df["log_size"]
    df["size_age"] = df["clin_size_long_diam_mm"] * df["age_approx"]
    df["hue_color_std"] = df["tbp_lv_H"] * df["tbp_lv_color_std_mean"]

    # positie op het lichaam
    df["dist_3d"] = np.sqrt(df["tbp_lv_x"] ** 2 + df["tbp_lv_y"] ** 2 + df["tbp_lv_z"] ** 2)
    return df


LESION_FEATURES = [
    "lesion_size_ratio", "lesion_shape_index", "perimeter_area_ratio", "log_area", "log_size",
    "border_complexity", "hue_contrast", "luminance_contrast", "color_diff", "color_uniformity",
    "visibility", "severity_index", "abcd_score", "size_age", "hue_color_std", "dist_3d",
]

# Groepen voor de ugly duclking vergelijkingen + ook per lichaamsdeel gaan kijken 
# moedervlekken zien er anders uit op andere plekken 
# Groepering zoals de 2de plaats van de competitie 

PATIENT_GROUPS = {
    "_pnorm": ["patient_id"],
    "_pnorm_site": ["patient_id", "anatom_site_general"],
    "_pnorm_locs": ["patient_id", "tbp_lv_location_simple"],
    "_pnorm_loc": ["patient_id", "tbp_lv_location"],
}

def patient_cols():
    return [c for c in NUM_COLS + LESION_FEATURES if c not in NO_PATIENT_NORM]

# Dermatologen kijken naar hoe anders een lesion is dan de andere lesions van dezelfde patiënt.
# Enkel lesions van de patiënt zelf gebruiken ==> geen labels ==> ook mogelijk op testset
# = UGLY DUCKLING features
# ook z-score binnen de groep per patient en per patient + lichaamsdeel
def add_patient_features(df, groups=PATIENT_GROUPS):
    df = df.copy()
    cols = patient_cols()
    x = df[cols].astype(np.float32)
    new = {}

    for suffix, by in groups.items():
        g = x.groupby([df[c] for c in by], dropna=False)
        z = (x - g.transform("mean")) / (g.transform("std") + EPS)
        z = z.fillna(0)  # patiënten met 1 letsel hebben een Nan standaardfout
        for c in cols:
            new[c + suffix] = z[c].astype(np.float32)

    rank = x.groupby(df["patient_id"]).rank(pct=True)
    for c in cols:
        new[c + "_prank"] = rank[c].astype(np.float32)

    new["n_lesions_patient"] = df.groupby("patient_id")["isic_id"].transform("count")
    new["n_lesions_site"] = df.groupby(["patient_id", "anatom_site_general"], dropna=False)["isic_id"].transform("count")
    new["n_lesions_locs"] = df.groupby(["patient_id", "tbp_lv_location_simple"], dropna=False)["isic_id"].transform("count")
    new["frac_lesions_locs"] = new["n_lesions_locs"] / new["n_lesions_patient"]

    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

COUNT_FEATURES = ["n_lesions_patient", "n_lesions_site", "n_lesions_locs", "frac_lesions_locs"]

# One hot encoding van de categorische features. De "levels" van train mee geven bij val en test ==> kolommen blijven gelijk.
def encode_categories(df, levels=None):
    if levels is None:
        levels = {c: sorted(df[c].dropna().unique().tolist()) for c in CAT_COLS if c in df.columns}
    onehot = {}
    for col, values in levels.items():
        for v in values:
            onehot[f"{col}={v}"] = (df[col] == v).astype(np.float32)
    df = pd.concat([df, pd.DataFrame(onehot, index=df.index)], axis=1)
    return df, levels

# Functie om alles samen te goeien: geeft een normaal df terug + df met features + levels van de categorische features van de one-hot encoding.
def build_features(df, levels=None):
    df = add_lesion_features(df)
    df = add_patient_features(df)
    df, levels = encode_categories(df, levels)
    groups = feature_groups(df.columns, levels)
    feature_cols = [c for cols in groups.values() for c in cols]
    return df, feature_cols, levels

# features per soort, is handig voor de ablatie
def feature_groups(columns, levels):
    columns = set(columns)
    pc = patient_cols()
    groups = {
        "origineel": NUM_COLS,
        "letsel": LESION_FEATURES,
        "patient_z": [c + "_pnorm" for c in pc],
        "patient_z_lichaamsdeel": [c + suf for suf in ["_pnorm_site", "_pnorm_locs", "_pnorm_loc"] for c in pc],
        "patient_rang": [c + "_prank" for c in pc],
        "aantallen": COUNT_FEATURES,
        "categorie": [f"{c}={v}" for c, vals in levels.items() for v in vals],
    }
    return {k: [c for c in v if c in columns] for k, v in groups.items()}

# De area under the curve (AUC) van elke feature apart, in elke fold gesplitst per patiënt.
# Betrouwbare features moeten in dezeelfde richting werken in elke fold zelf
# Maar weinig maligne lesions ==> enkel gebruiken op train split, anders features met validatiedata
def feature_stability(df, feature_cols, n_splits=5, seed=42):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = {c: [] for c in feature_cols}

    for _, idx in sgkf.split(df, df["target"], groups=df["patient_id"]):
        part = df.iloc[idx]
        y = part["target"].values
        for c in feature_cols:
            x = part[c].values.astype(float)
            ok = ~np.isnan(x)
            if ok.sum() < 10 or len(np.unique(y[ok])) < 2 or np.std(x[ok]) == 0:
                aucs[c].append(np.nan)
            else:
                aucs[c].append(roc_auc_score(y[ok], x[ok]))
    fold_auc = pd.DataFrame(aucs).T          # rijen = features en kolommen = folds
    mean = fold_auc.mean(axis=1)
    direction = np.sign(mean - 0.5)           # +1: hoger = meer risico en -1: lager = meer risico
    aligned = 0.5 + (fold_auc - 0.5).mul(direction, axis=0)

    res = pd.DataFrame({
        "auc_mean": aligned.mean(axis=1),
        "auc_std": aligned.std(axis=1),
        "auc_min": aligned.min(axis=1),
        "same_direction": (aligned > 0.5).all(axis=1),
        "higher_is_riskier": direction > 0,
    })
    return res.sort_values("auc_mean", ascending=False)


#  Alle features die in alle folds werken bijhouden, eventueel weggooien van bijna-duplicaten (|r| > max_corr)
def select_features(stability, df, min_auc=0.55, max_corr=0.95, sample_size=50000, seed=42, corr_method="spearman"):
    keep = stability[(stability["auc_mean"] >= min_auc) & stability["same_direction"]].index.tolist()

    sample = df[keep]
    if len(sample) > sample_size:
        sample = sample.sample(sample_size, random_state=seed)
    corr = sample.astype(float).corr(method=corr_method).abs()

    selected = []
    for c in keep:  # keep is al gesorteerd van beste naar slechtste
        if all(corr.loc[c, s] < max_corr for s in selected):
            selected.append(c)
    return selected


#Nan vervangen door mediaan en al de nuttige (niet leeftijd etc) features standaardiseren met de statistieken van de train split. 
class MetaScaler:

    def __init__(self, cols):
        self.cols = list(cols)

    def fit(self, df):
        x = df[self.cols].astype(float)
        self.median = x.median()
        x = x.fillna(self.median)
        self.mean = x.mean()
        self.std = x.std().replace(0, 1)
        return self

    def transform(self, df):
        x = df[self.cols].astype(float).fillna(self.median)
        x = (x - self.mean) / self.std
        return x.clip(-5, 5).values.astype(np.float32)  # uitschieters afkappen

    # om mee te bewaren in de checkpoint
    def state_dict(self):
        return {"cols": self.cols, "median": self.median.to_dict(),
                "mean": self.mean.to_dict(), "std": self.std.to_dict()}

    @classmethod
    def from_state_dict(cls, state):
        s = cls(state["cols"])
        s.median = pd.Series(state["median"])
        s.mean = pd.Series(state["mean"])
        s.std = pd.Series(state["std"])
        return s



# PCA uittessten aangezien de professor zei dat dit wel nuttig kon zijn na de oefening
# PCA op gestandaardiseerde kolommen als extra features.
# Standaardiseren want PCA is gevoelig voor de schaal van de kolommen.
COLOR_COLS = [
    "tbp_lv_A", "tbp_lv_Aext", "tbp_lv_B", "tbp_lv_Bext", "tbp_lv_C", "tbp_lv_Cext",
    "tbp_lv_H", "tbp_lv_Hext", "tbp_lv_L", "tbp_lv_Lext",
    "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL", "tbp_lv_deltaLB", "tbp_lv_deltaLBnorm",
    "tbp_lv_color_std_mean", "tbp_lv_radial_color_std_max", "tbp_lv_stdL", "tbp_lv_stdLExt", "tbp_lv_norm_color",
]


class PCAFeatures:

    def __init__(self, cols, n_components=5, prefix="pca"):
        self.cols = list(cols)
        self.n_components = n_components
        self.prefix = prefix

    def fit(self, df):
        self.scaler = MetaScaler(self.cols).fit(df)
        self.pca = PCA(n_components=self.n_components, random_state=0).fit(self.scaler.transform(df))
        return self

    def transform(self, df):
        comps = self.pca.transform(self.scaler.transform(df))
        names = [f"{self.prefix}_{i + 1}" for i in range(comps.shape[1])]
        return pd.DataFrame(comps.astype(np.float32), columns=names, index=df.index)


# LEEFTIJD
# Leeftijd zat tot nu toe enkel als ruwe kolom in het model (+ size_age).
# Hier 2 nieuwe ideeën:
#   1) interacties: bv basaalcelcarcinoom zit vooral op hoofd/hals bij oudere patiënten
#   2) "ugly duckling" t.o.v. leeftijdsgenoten: hoe raar is dit letsel vergeleken met letsels van ANDERE
#      patiënten van dezelfde leeftijd (en evt geslacht / lichaamsdeel)? Een vlek van 6 mm is normaal op 30, niet op 75.

AGE_BINS = [-np.inf, 40, 55, 70, np.inf]
AGE_LABELS = ["<40", "40-55", "55-70", "70+"]


def age_bin(df):
    # leeftijdsgroep als tekst, ontbrekende leeftijd ==> eigen groep "?"
    b = pd.cut(df["age_approx"], AGE_BINS, labels=AGE_LABELS, right=False)
    return b.astype(object).fillna("?").astype(str)


# Interacties met leeftijd: enkel deze rij nodig (geen labels, geen andere patiënten) ==> mag op alle data
def add_age_features(df):
    df = df.copy()
    age = df["age_approx"]
    head_neck = (df["anatom_site_general"] == "head/neck").astype(np.float32)
    df["age_x_headneck"] = age * head_neck
    df["age_x_H"] = age * df["tbp_lv_H"]
    df["age_x_nevi"] = age * df["tbp_lv_nevi_confidence"]
    df["age_x_color"] = age * df["tbp_lv_norm_color"]
    df["age_x_deltaB"] = age * df["tbp_lv_deltaB"]
    # leeftijd t.o.v. de andere patiënten van hetzelfde ziekenhuis (populaties verschillen per ziekenhuis)
    df["age_rel_hospital"] = age - df.groupby("attribution")["age_approx"].transform("median")
    return df


AGE_FEATURES = ["age_x_headneck", "age_x_H", "age_x_nevi", "age_x_color", "age_x_deltaB", "age_rel_hospital"]


# Z-score t.o.v. alle letsels van ANDERE patiënten in dezelfde groep (bv leeftijdsgroep + geslacht).
# Gebruikt statistieken over andere patiënten ==> fitten op de train-fold (via extra= in cv_oof), net zoals PCAFeatures.
# Op de testset gebruik je dan de statistieken van de train set.
class AgeGroupZ:

    def __init__(self, cols, by=("age_bin",), suffix="_agez", min_count=30):
        self.cols = list(cols)
        self.by = list(by)
        self.suffix = suffix
        self.min_count = min_count  # te kleine groepen ==> globale statistieken gebruiken

    def _key(self, df):
        parts = [age_bin(df) if b == "age_bin" else df[b].astype(object).fillna("?").astype(str) for b in self.by]
        key = parts[0]
        for p in parts[1:]:
            key = key + "|" + p
        return key

    def fit(self, df):
        x = df[self.cols].astype(np.float32)
        g = x.groupby(self._key(df).values)
        count = g.size()
        ok = count[count >= self.min_count].index
        self.mean = g.mean().loc[ok]
        self.std = g.std().loc[ok]
        self.global_mean = x.mean()
        self.global_std = x.std()
        return self

    def transform(self, df):
        key = self._key(df).values
        mean = self.mean.reindex(key).fillna(self.global_mean)  # onbekende/kleine groep ==> globaal
        std = self.std.reindex(key).fillna(self.global_std)
        z = (df[self.cols].astype(np.float32).values - mean.values) / (std.values + EPS)
        names = [c + self.suffix for c in self.cols]
        return pd.DataFrame(z.astype(np.float32), columns=names, index=df.index)



# PATIËNTNIVEAU
# De z-scores en rangen binnen de patiënt halen het niveau van de patiënt juist weg:
# een letsel met z = 2 bij iemand met allemaal lichte vlekjes is iets anders dan bij iemand met veel donkere moedervlekken.
# De foutenstudie toonde dat n_lesions_patient (ook info over de patiënt zelf) wel echt helpt ==> hier meer van die info.
# Alles is label-vrij en enkel binnen 1 patiënt berekend ==> mag op alle data, net zoals add_patient_features.

# belangrijkste kolommen (kleur, grootte, vorm, nevi) om de patiënt mee te beschrijven
AGG_COLS = [
    "tbp_lv_H", "tbp_lv_deltaB", "tbp_lv_B", "tbp_lv_nevi_confidence", "tbp_lv_norm_color",
    "clin_size_long_diam_mm", "tbp_lv_areaMM2", "tbp_lv_color_std_mean", "tbp_lv_norm_border", "tbp_lv_eccentricity",
]
ATYPICAL_Z = 2.0  # vanaf welke |z| binnen de patiënt een letsel "raar" is


def add_patient_level_features(df):
    """Moet na build_features (gebruikt de _pnorm z-scores)."""
    df = df.copy()
    pid = df["patient_id"]
    new = {}

    # 1) beschrijving van de patiënt zelf: gemiddelde en spreiding van zijn letsels
    x = df[AGG_COLS].astype(np.float32)
    g = x.groupby(pid)
    mean, std = g.transform("mean"), g.transform("std")
    for c in AGG_COLS:
        new["pat_mean_" + c] = mean[c]
        new["pat_std_" + c] = std[c].fillna(0)

    # 2) atypie: hoe "raar" is dit letsel over alle belangrijke kolommen samen, en hoeveel rare letsels heeft de patiënt?
    absz = df[[c + "_pnorm" for c in AGG_COLS]].abs()
    atyp_score = absz.mean(axis=1)
    atyp_max = absz.max(axis=1)
    is_atyp = (atyp_max > ATYPICAL_Z).astype(np.float32)
    new["atyp_score"] = atyp_score
    new["atyp_max"] = atyp_max
    new["atyp_prank"] = atyp_score.groupby(pid).rank(pct=True)
    new["is_most_atypical"] = (atyp_score == atyp_score.groupby(pid).transform("max")).astype(np.float32)
    new["pat_n_atypical"] = is_atyp.groupby(pid).transform("sum")
    new["pat_frac_atypical"] = is_atyp.groupby(pid).transform("mean")
    new["pat_max_atyp"] = atyp_score.groupby(pid).transform("max")

    # 3) robuuste z-score binnen de patiënt: mediaan en MAD i.p.v. gemiddelde en std.
    #    Bij de gewone z-score maakt 1 heel raar letsel de std zelf groter, waardoor het minder opvalt.
    cols = patient_cols()
    x = df[cols].astype(np.float32)
    g = x.groupby(pid)
    med = g.transform("median")
    mad = (x - med).abs().groupby(pid).transform("median") * 1.4826
    scale = mad.where(mad > EPS, g.transform("std"))  # MAD = 0 (veel gelijke waarden) ==> std gebruiken
    rz = ((x - med) / (scale + EPS)).clip(-50, 50).fillna(0)
    for c in cols:
        new[c + "_probust"] = rz[c].astype(np.float32)

    new = pd.DataFrame(new, index=df.index).astype(np.float32)
    return pd.concat([df, new], axis=1)


PATIENT_AGG_FEATURES = [f"pat_{s}_{c}" for c in AGG_COLS for s in ("mean", "std")]
ATYPICAL_FEATURES = ["atyp_score", "atyp_max", "atyp_prank", "is_most_atypical",
                     "pat_n_atypical", "pat_frac_atypical", "pat_max_atyp"]


def robust_z_features():
    return [c + "_probust" for c in patient_cols()]


# Ugly-duckling op de CNN-score: hoe verdacht is dit letsel volgens de CNN, vergeleken met de andere letsels
# van dezelfde patiënt. Enkel op OOF-voorspellingen gebruiken: alle letsels van een patiënt zitten in dezelfde fold,
# dus hun CNN-scores komen van hetzelfde model en zijn onderling vergelijkbaar.
def add_cnn_patient_features(df, names=("cnn", "cnn_lesion")):
    new = {}
    for name in names:
        g = df.groupby("patient_id")[name]
        mean, std = g.transform("mean"), g.transform("std")
        new[name + "_pnorm"] = ((df[name] - mean) / (std + EPS)).fillna(0)
        new[name + "_prank"] = g.rank(pct=True)
        new[name + "_pratio"] = df[name] / (mean + EPS)
    new = pd.DataFrame(new, index=df.index).astype(np.float32)
    return pd.concat([df, new], axis=1)
