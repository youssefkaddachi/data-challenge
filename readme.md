# MAG Challenge — Pipeline de Prédiction des Opportunités

## Table des matières

1. [Vue d'ensemble](#1-vue-densemble)
2. [Structure du projet](#2-structure-du-projet)
3. [Installation](#3-installation)
4. [Données attendues](#4-données-attendues)
5. [Pipeline complet](#5-pipeline-complet)
6. [Utilisation](#6-utilisation)
7. [Architecture du modèle](#7-architecture-du-modèle)
8. [Feature Engineering](#8-feature-engineering)
9. [Anti-leakage](#9-règle-anti-leakage)
10. [Évaluation](#10-évaluation)
11. [Format de sortie](#11-format-de-sortie)
12. [FAQ](#12-faq)

---

## 1. Vue d'ensemble

Ce pipeline prédit les **opportunités profitables** sur un réseau électrique pour un mois cible `M+1`, à partir des données disponibles au **cutoff du 7 du mois M**.

### Définition d'une opportunité

Une opportunité est un triplet `(EID, PEAKID, MONTH)` où :

- `EID` — identifiant d'un élément du réseau
- `PEAKID` — profil horaire (`0 = OFF`, `1 = ON`)
- `MONTH` — mois cible au format `YYYY-MM`

Une opportunité est **profitable** si :

```
PROFIT = |PR| - COST > 0

où :
  PR   = somme des prix réalisés horaires du mois (PRICEREALIZED)
  COST = coût mensuel de l'opportunité (C)
```

### Règle du cutoff

```
Au 7 du mois M (cutoff) :
  ✅ Disponible → prix réalisés J1-J7 de M
  ✅ Disponible → coût mensuel C de M
  ✅ Disponible → simulations mensuelles de M et M+1 (3 scénarios)
  ✅ Disponible → simulations journalières jusqu'au J7 de M
  ❌ Indisponible → prix réalisés après J7 de M
  ❌ Indisponible → coût de M+1
```

---

## 2. Structure du projet

```
project/
│
├── main.py                          # Point d'entrée du pipeline
├── README.md                        # Ce fichier
├── requirements.txt                 # Dépendances Python
│
├── data/                            # Données sources (--data-dir)
│   ├── prices/
│   │   ├── prices.parquet           # ou prices_2020.parquet, ...
│   ├── costs/
│   │   ├── costs.parquet            # ou costs_2020.parquet, ...
│   ├── sim_daily/
│   │   ├── sim_daily_2020.parquet
│   │   └── sim_daily_2021.parquet
│   └── sim_monthly/
│       ├── sim_monthly_2020.parquet
│       └── sim_monthly_2021.parquet
│
└── processed/                       # Sorties générées (OUTPUT_DIR)
    ├── TRAINING/                    # Dataset d'entraînement
    │   └── target_df.parquet
    ├── TEST/                        # Dataset de test
    │   └── target_df.parquet
    ├── CACHE/                       # Cache unifié
    │   ├── dataset.parquet          # ⭐ Dataset complet avec toutes les features
    │   └── dataset_meta.parquet     # Mois disponibles dans le cache
    ├── MODELS/                      # Modèles sauvegardés
    │   ├── lgbm_clf_fold_1.pkl      # Classifieurs LightGBM (5 folds)
    │   ├── lgbm_reg_fold_1.pkl      # Régresseurs LightGBM (5 folds)
    │   ├── lgbm_reg_scaler_fold_1.pkl
    │   ├── fold_results.pkl         # Métriques par fold
    │   ├── best_clf_params.pkl      # Hyperparamètres optimisés (Optuna)
    │   ├── best_reg_params.pkl
    │   ├── cluster_scaler.pkl       # StandardScaler pour clustering
    │   ├── kmeans.pkl               # KMeans EID
    │   └── optuna_study.pkl         # Étude Optuna complète
    └── FIGURES/                     # Visualisations
        ├── eda_profitability.png
        ├── fold_results.png
        ├── feature_importance.png
        ├── test_evaluation.png
        ├── optuna_importance.png
        └── optuna_history.png

opportunities.csv                    # ⭐ Fichier de sortie final
```

---

## 3. Installation

```bash
# Cloner le projet
git clone <repo-url>
cd mag-challenge

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### requirements.txt

```
polars>=0.20.0
pandas>=2.0.0
numpy>=1.24.0
lightgbm>=4.0.0
scikit-learn>=1.3.0
optuna>=3.0.0
joblib>=1.3.0
python-dateutil>=2.8.0
pyarrow>=12.0.0
```

---

## 4. Données attendues

### 4.1 Prix réalisés (`sim_daily/prices/`)

| Colonne | Type | Description |
|---|---|---|
| `EID` | String | Identifiant réseau |
| `DATETIME` | Datetime | Horodatage Hour Ending (HE) |
| `PEAKID` | Int | 0=OFF, 1=ON |
| `PRICEREALIZED` | Float | Prix réalisé horaire |

> **Zéro implicite** : les lignes absentes indiquent un prix nul.

### 4.2 Coûts (`costs/`)

| Colonne | Type | Description |
|---|---|---|
| `EID` | String | Identifiant réseau |
| `MONTH` | String | Format `YYYY-MM` |
| `PEAKID` | Int | 0=OFF, 1=ON |
| `C` | Float | Coût mensuel |

> **Zéro implicite** : les lignes absentes indiquent un coût nul.

### 4.3 Simulations mensuelles (`sim_monthly/`)

| Colonne | Type | Description |
|---|---|---|
| `SCENARIOID` | Int | 1, 2 ou 3 |
| `EID` | String | Identifiant réseau |
| `DATETIME` | Datetime | Horodatage horaire |
| `PEAKID` | Int | 0=OFF, 1=ON |
| `ACTIVATIONLEVEL` | Float | Niveau d'activation simulé |
| `WINDIMPACT` | Float | Impact éolien |
| `SOLARIMPACT` | Float | Impact solaire |
| `HYDROIMPACT` | Float | Impact hydraulique |
| `NONRENEWBALIMPACT` | Float | Impact non-renouvelable |
| `EXTERNALIMPACT` | Float | Impact externe |
| `LOADIMPACT` | Float | Impact charge |
| `TRANSMISSIONOUTAGEIMPACT` | Float | Impact indisponibilité réseau |
| `PSM` | Float | Price Setting Metric |

> Les simulations pour le mois `M+1` sont produites **avant le 7 du mois M**.

### 4.4 Simulations journalières (`sim_daily/`)

Mêmes colonnes que les simulations mensuelles, avec `PSD` à la place de `PSM`.

---

## 5. Pipeline complet

```
                    ┌─────────────────────────────────────────┐
                    │           PHASE ENTRAÎNEMENT            │
                    │         (notebook de formation)         │
                    └─────────────────────────────────────────┘
                                       │
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
    build_training_dataset()   build_training_dataset()  build_training_dataset()
       (TRAINING/)                  (TEST/)                (CACHE/ - complet)
              │                        │
              ▼                        ▼
    add_temporal_features()    add_temporal_features()
              │
              ▼
    extract_features_for_ml()         ← fit clustering → MODELS/
       is_training=True
              │
              ▼
    run_optuna(n_trials=50)           ← optimise clf + reg conjointement
              │                          sauvegarde best_*_params.pkl
              ▼
    train_lgbm_timeseries()           ← 5 folds TimeSeriesSplit
       clf: LGBMClassifier             sauvegarde lgbm_*_fold_*.pkl
       reg: LGBMRegressor              sauvegarde fold_results.pkl
       RobustScaler sur target reg


                    ┌─────────────────────────────────────────┐
                    │           PHASE INFÉRENCE               │
                    │              main.py                    │
                    └─────────────────────────────────────────┘
                                       │
              ┌────────────────────────┼───────────────────────┐
              ▼                        ▼                       ▼
    validate_data_dir()     check_availability()     init_directories()
              │
              ▼
    get_inference_dataset()
       ⚡ Load CACHE/dataset.parquet    (si existe)
       🔨 build_full_cache()           (premier run ou --no-cache)
              │
              ▼
    load_models()                     ← charge 5×(clf + reg + scaler)
              │
              ▼
    predict_ensemble()                ← pondéré par AUC de chaque fold
       proba    = Σ wᵢ × CLFᵢ.predict_proba()
       profit   = Σ wᵢ × scaler⁻¹(REGᵢ.predict())
              │
              ▼
    RANKING_SCORE = PROBA × max(0, E[PROFIT])
              │
              ▼
    select_opportunities()
       • PRED_PROFITABLE == 1
       • Sort par RANKING_SCORE desc
       • [10, 100] opportunités/mois
       • Unicité (TARGET_MONTH, PEAK_TYPE, EID)
              │
              ▼
    opportunities.csv
```

---

## 6. Utilisation

### Commande de base

```bash
python main.py --start-month 2022-01 --end-month 2023-12
```

### Toutes les options

```bash
python main.py \
  --start-month 2022-01 \
  --end-month   2023-12 \
  --n-select    50 \
  --data-dir    /path/to/data \
  --extend-horizon \
  --no-cache
```

### Description des arguments

| Argument | Requis | Défaut | Description |
|---|---|---|---|
| `--start-month` | ✅ | — | Mois de début `YYYY-MM` |
| `--end-month` | ✅ | — | Mois de fin `YYYY-MM` |
| `--n-select` | ❌ | `50` | Opportunités par mois `[10–100]` |
| `--data-dir` | ❌ | voir config | Répertoire racine des données |
| `--extend-horizon` | ❌ | `False` | Inclure `end-month + 1` dans les prédictions |
| `--no-cache` | ❌ | `False` | Forcer la reconstruction du cache |

### `--extend-horizon` expliqué

```
Sans --extend-horizon :
  --end-month 2023-12  →  prédictions pour 2022-01 ... 2023-12

Avec --extend-horizon :
  --end-month 2023-12  →  prédictions pour 2022-01 ... 2023-12 + 2024-01

Pourquoi c'est valide ?
  Au cutoff du 7 décembre 2023 :
    ✅ Sim mensuelles de janvier 2024 déjà produites
    ✅ Features de décembre 2023 disponibles (J1-J7)
    → Prédiction de janvier 2024 sans données du futur
```

### `--no-cache` expliqué

```
Premier run  → build_full_cache() traite tous les fichiers
               → sauvegarde CACHE/dataset.parquet
               ⏱ Long (quelques minutes selon volume)

Runs suivants → charge directement dataset.parquet
               ⚡ Rapide

--no-cache   → force la reconstruction complète
               Utile si les données sources ont été mises à jour
               ou si les hyperparamètres de clustering ont changé
```

---

## 7. Architecture du modèle

### Double modèle : Classification + Régression

```
Pour chaque triplet (EID, PEAKID, MONTH) :

  Classifieur LightGBM
  ─────────────────────
  Input  : features de M
  Output : P(PROFITABLE = 1) ∈ [0, 1]
  Entraîné sur : tous les triplets actifs
  class_weight = 'balanced' (déséquilibre 74%/26%)

  Régresseur LightGBM
  ─────────────────────
  Input  : features de M
  Output : E[PROFIT | PROFITABLE = 1]
  Entraîné sur : triplets profitables uniquement
  Target : RobustScaler(PROFIT) → résistant aux outliers

  Score de ranking final
  ─────────────────────
  RANKING_SCORE = P(profitable) × max(0, E[PROFIT])
  → discrimine probabilité ET magnitude économique
```

### Ensemble pondéré par AUC

```
5 modèles entraînés sur 5 folds TimeSeriesSplit :

  Fold 1 : Train [M₁ ... M₁₂]  → Val [M₁₃ ... M₁₅]  → AUC₁
  Fold 2 : Train [M₁ ... M₁₅]  → Val [M₁₆ ... M₁₈]  → AUC₂
  Fold 3 : Train [M₁ ... M₁₈]  → Val [M₁₉ ... M₂₁]  → AUC₃
  Fold 4 : Train [M₁ ... M₂₁]  → Val [M₂₂ ... M₂₄]  → AUC₄
  Fold 5 : Train [M₁ ... M₂₄]  → Val [M₂₅ ... M₂₇]  → AUC₅

  Poids : wᵢ = AUCᵢ / Σ AUCⱼ

  Proba finale  = Σ wᵢ × CLFᵢ(x)
  Profit final  = Σ wᵢ × scaler⁻¹(REGᵢ(x))
```

### Optimisation Optuna

```
50 trials × 3 folds (rapide)
Objectif : 0.7 × AUC + 0.3 × R²

Hyperparamètres optimisés (classifieur et régresseur séparément) :
  - learning_rate    : [0.01, 0.1]  log-scale
  - num_leaves       : [16, 128]
  - max_depth        : [3, 10]
  - min_child_samples: [10, 100]
  - subsample        : [0.5, 1.0]
  - colsample_bytree : [0.5, 1.0]
  - reg_alpha        : [1e-8, 10]   log-scale
  - reg_lambda       : [1e-8, 10]   log-scale

Pruning : MedianPruner (coupe les mauvais trials dès le fold 2)
```

---

## 8. Feature Engineering

### Vue d'ensemble des features

```
Pour prédire PROFITABLE(M+1) :

Sources                          Features produites
─────────────────────────────────────────────────────────────────────
Sim mensuelle M+1 (3 scénarios)  PSM_M_1/2/3, ACTIVATIONLEVEL_M_1/2/3
                                 WINDIMPACT_M_*, SOLARIMPACT_M_*, ...
                                 PSM_VOLATILITY_M_*

Sim mensuelle M (3 scénarios)    Mêmes colonnes, alignées sur M+1
                                 via offset=1

Sim daily J1-J7 de M             *_DAILY_CUTOFF_1/2/3
                                 PSD_DAILY_VOLATILITY_CUTOFF_*

Prix réalisés J1-J7 de M         AVG_PRICE_CUTOFF
                                 PRICE_RANGE_CUTOFF
                                 PRICE_VOLATILITY_CUTOFF

Coût mensuel de M                COST_M

Features temporelles             MONTH_NUM, YEAR, MONTH_SIN, MONTH_COS
                                 QUARTER, SEASON_ENC, IS_PEAK_SEASON

Lags (M-1, M-2, M-3)            PROFIT_lag1/2/3, PR_lag1/2/3
                                 COST_lag1/2/3, PROFITABLE_lag1/2/3

Rolling (3/6/12m)                *_roll_mean_3/6/12m
                                 *_roll_std_3/6/12m

Momentum                         PROFIT_momentum, PR_momentum

Clustering EID                   EID_CLUSTER (5 groupes)
                                 CLUSTER_DISTANCE

Interactions                     PSM_SHARPE, PSM_SCENARIO_SPREAD
                                 PSM_MEAN_X_COST, PRICE_X_VOLATILITY
                                 PR_COST_RATIO_lag1

Ratios                           PROFIT_VS_EID_MEAN, PR_VS_MARKET
                                 COST_VS_EID_MEAN, PROFITABLE_STREAK
```

### Détail des features d'interaction

```python
# PSM Sharpe Ratio — signal/bruit entre scénarios
PSM_SHARPE = -mean(PSM_1, PSM_2, PSM_3) / std(PSM_1, PSM_2, PSM_3)
# Interprétation : PSM très négatif + faible variance = forte opportunité

# PSM Scenario Spread — incertitude entre scénarios
PSM_SCENARIO_SPREAD = max(PSM_1,2,3) - min(PSM_1,2,3)
# Interprétation : spread élevé = prédictions divergentes = risque élevé

# Profitable Streak — momentum de profitabilité
PROFITABLE_STREAK = nombre de mois consécutifs profitables avant M
# Interprétation : nœud historiquement fiable
```

---

## 9. Règle anti-leakage

Le respect strict de la chronologie est critique. Voici les règles appliquées :

```
TARGET : PROFITABLE(M+1)

Source                  MONTH utilisé  Shift appliqué  Leakage ?
──────────────────────────────────────────────────────────────────
Sim mensuelle M+1       M+1            aucun (direct)  ❌ Non
Sim mensuelle M         M              offset=+1       ❌ Non
Prix J1-J7              M              offset=+1       ❌ Non
Coût C                  M              offset=+1       ❌ Non
Sim daily J1-J7         M              offset=+1       ❌ Non
                        + filter day ≤ 7

Lag k (PROFIT, PR...)   M-k            shift(k)        ❌ Non
Rolling mean/std        M-1 ... M-w    shift(1)        ❌ Non
Cluster EID             Profil moyen   (historique)    ❌ Non

INTERDIT : prix après J7 de M, coût de M+1, sim daily après J7
```

---

## 10. Évaluation

### Métriques statistiques

| Métrique | Description |
|---|---|
| **F1-Score** | Équilibre précision/rappel sur la classe profitable |
| **AUC-ROC** | Qualité du ranking des probabilités |

### Métriques économiques

| Métrique | Description |
|---|---|
| `profit_captured` | Somme des profits réels des triplets prédits profitables |
| `profit_oracle` | Profit théorique maximum (prédiction parfaite) |
| `profit_naive` | Profit si on prédit tout profitable (baseline) |
| `losses_captured` | Pertes incluses dans les faux positifs |
| `capture_rate` | `profit_captured / profit_oracle` — % du max atteignable |

### Visualisations générées

```
FIGURES/
├── eda_profitability.png    Pie charts avant/après zéros implicites
│                            + histogramme distribution PROFIT
│
├── eda_temporal.png         Évolution temporelle du taux de profitabilité
│                            + scatter PR vs COST
│
├── fold_results.png         AUC / F1 / R² / Capture Rate par fold
│                            + distribution OOF probas
│                            + PROFIT réel vs prédit (régresseur)
│
├── feature_importance.png   Top 20 features — classifieur et régresseur
│
├── test_evaluation.png      ROC curve + distribution probas test
│                            + profit cumulé par rank
│                            + RANKING_SCORE vs PROFIT réel
│
├── optuna_importance.png    Importance des hyperparamètres (Optuna)
└── optuna_history.png       Historique du score Optuna par trial
```

---

## 11. Format de sortie

### `opportunities.csv`

Fichier CSV à la racine du projet avec exactement 3 colonnes :

```csv
TARGET_MONTH,PEAK_TYPE,EID
2022-07,ON,E042
2022-07,OFF,E017
2022-08,ON,E099
...
```

| Colonne | Format | Description |
|---|---|---|
| `TARGET_MONTH` | `YYYY-MM` | Mois cible prédit |
| `PEAK_TYPE` | `ON` ou `OFF` | Profil horaire (PEAKID 1→ON, 0→OFF) |
| `EID` | String | Identifiant de l'élément réseau |

### Contraintes validées automatiquement

```
✅ Minimum 10 opportunités par mois (total ON + OFF)
✅ Maximum 100 opportunités par mois (total ON + OFF)
✅ Aucun doublon (TARGET_MONTH, PEAK_TYPE, EID) unique
```

Si un mois a moins de 10 opportunités prédites profitables,
le pipeline complète automatiquement avec les meilleurs candidats
non profitables triés par probabilité descendante.

---

## 12. FAQ

**Q : Le premier run est lent, pourquoi ?**

Le premier run construit `CACHE/dataset.parquet` en traitant tous les fichiers de simulation disponibles. Ce processus peut prendre plusieurs minutes selon le volume. Les runs suivants chargent directement le cache et sont très rapides.

**Q : Comment mettre à jour le cache si les données ont changé ?**

```bash
python main.py --start-month 2020-01 --end-month 2023-12 --no-cache
```

**Q : Puis-je utiliser des données réparties sur plusieurs fichiers annuels ?**

Oui. Le pipeline accepte aussi bien un fichier unique (`prices.parquet`) que des fichiers annuels (`prices_2020.parquet`, `prices_2021.parquet`, etc.). La détection est automatique.

**Q : Que se passe-t-il si ma période demandée est partiellement disponible ?**

Le pipeline émet un avertissement et traite uniquement les mois disponibles. Le fichier `opportunities.csv` contiendra uniquement les mois traités.

**Q : Comment interpréter le RANKING_SCORE ?**

```
RANKING_SCORE = P(profitable) × max(0, E[PROFIT])

Un score élevé indique :
  - Une forte probabilité d'être profitable (P élevé)
  - ET un profit attendu élevé (E[PROFIT] élevé)

Rank 1 = meilleure opportunité économique ajustée au risque
```

**Q : Pourquoi entraîner le régresseur uniquement sur les triplets profitables ?**

Le régresseur sert exclusivement au **ranking** des opportunités déjà classifiées comme profitables. L'entraîner sur les non-profitables biaiserait ses prédictions vers 0 et dégraderait la qualité du ranking. La magnitude absolue du profit prédit importe moins que l'**ordre relatif**.