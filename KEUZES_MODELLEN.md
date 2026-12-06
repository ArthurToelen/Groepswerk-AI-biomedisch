# Keuzes modellen (metadata)

Vervolg op `KEUZES_PREPROCESSING.md`. Aparte file omdat die nog niet op GitHub staat: zodra die gepusht is,
deze stukken daar onder bijzetten en deze file verwijderen.

## XGBoost naast LightGBM, gecombineerd via rangorde

**Wat:** XGBoost toegevoegd (`Python files/gbdt.py`) met dezelfde aanpak als `train_lgbm`: 3 seeds, telkens alle
maligne + 100x zoveel random benigne beelden, instellingen zo dicht mogelijk bij die van LightGBM.
Daarna de voorspellingen van LightGBM en XGBoost gecombineerd door hun rangen te middelen (`rank_blend`).
`tabular.py` is niet aangepast.

**Waarom:** twee verschillende boommodellen maken deels andere fouten, dus combineren kan die fouten deels opheffen.
Rangen i.p.v. kansen omdat de kansen van verschillende modellen op een andere schaal staan en pAUC enkel naar de
volgorde kijkt.

**Bron:** 2e en 3e plaats combineerden meerdere boommodellen
(https://zenn.dev/yuto_mo/articles/9585f0bf4d458b, https://zenn.dev/yuto_mo/articles/d3411b501679d4).

**Resultaat** (notebook `modellen_vergelijken.ipynb`, 324 features, vaste folds, OOF pAUC):

| Model | OOF pAUC | fold mean ± std |
|---|---|---|
| LightGBM | 0.1677 | 0.1715 ± 0.0148 |
| XGBoost | 0.1679 | 0.1712 ± 0.0140 |
| Blend LGB + XGB | 0.1681 | 0.1716 ± 0.0144 |

- Blend +0.0004 tegenover LightGBM: ruis (grens 0.005), geen winst.
- Spearman tussen beide modellen = 0.981: ze rangschikken bijna hetzelfde, dus combineren heeft weinig effect.
- LightGBM geeft hier 0.1677 i.p.v. 0.1672 in feature_ablation3 met dezelfde features en folds. Waarschijnlijk een
  andere LightGBM-versie in de nieuwste Kaggle-container; binnen de ruis.

**Beslissing (voorstel):** voorlopig enkel LightGBM houden, XGBoost voegt in deze vorm niets toe en kost bijna
dubbel zoveel rekentijd. Meer verschil verwachten we bij het combineren met het beeldmodel.
