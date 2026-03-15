#!/usr/bin/env python3
"""
main.py — Point d'entrée du pipeline de prédiction des opportunités.

Usage:
    python main.py --start-month 2020-01 --end-month 2023-12
    python main.py --start-month 2020-01 --end-month 2023-12 --n-select 50
    python main.py --start-month 2020-01 --end-month 2023-12 --no-cache
    python main.py --start-month 2020-01 --end-month 2023-12 --data-dir /path/to/data
    python main.py --start-month 2020-01 --end-month 2023-12 --extend-horizon
"""

import argparse
import os
import gc
import warnings
from glob import glob
from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from dateutil.relativedelta import relativedelta

# ════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════
DEFAULT_DATA_DIR = "/home/mseydifaye/Projets/MAG Energie/data"
OUTPUT_DIR = "/home/mseydifaye/Projets/MAG Energie/processed"
OUTPUT_CSV = "opportunities.csv"
CUTOFF_DAY = 7
OFFSET = 1
N_LAGS = 3
N_CLUSTERS = 5
N_SELECT_MIN = 10
N_SELECT_MAX = 100
N_SELECT_DEFAULT = 50

# ── Sous-répertoires standardisés ────────────────────────────────────
TRAINING_DIR = os.path.join(OUTPUT_DIR, "TRAIN")
TEST_DIR = os.path.join(OUTPUT_DIR, "TEST")
CACHE_DIR = os.path.join(OUTPUT_DIR, "CACHE")
MODELS_DIR = os.path.join(OUTPUT_DIR, "MODELS")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "FIGURES")

# Fichier cache unifié — contient temporal + ML features
CACHE_FILE = os.path.join(CACHE_DIR, "dataset.parquet")
CACHE_META = os.path.join(CACHE_DIR, "dataset_meta.parquet")

EXCLUDE_COLS = ["EID", "PEAKID", "MONTH", "PROFIT", "PROFITABLE", "PR", "COST"]

TARGET_CLF = "PROFITABLE"
TARGET_REG = "PROFIT"


def init_directories():
    for d in [TRAINING_DIR, TEST_DIR, CACHE_DIR, MODELS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)
    print("✅ Répertoires initialisés :")
    for d in [TRAINING_DIR, TEST_DIR, CACHE_DIR, MODELS_DIR, FIGURES_DIR]:
        print(f"   {d}")
    print()


# ════════════════════════════════════════════════════════════════════
# ARGUMENT PARSER
# ════════════════════════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(
        description="Prédit les opportunités profitables pour une période donnée.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--start-month",
        type=str,
        required=True,
        help="Mois de début au format YYYY-MM (ex: 2020-01)",
    )
    parser.add_argument(
        "--end-month",
        type=str,
        required=True,
        help="Mois de fin au format YYYY-MM (ex: 2023-12)",
    )
    parser.add_argument(
        "--n-select",
        type=int,
        default=N_SELECT_DEFAULT,
        help=(
            f"Nombre d'opportunités par mois [{N_SELECT_MIN}-{N_SELECT_MAX}]\n"
            f"(défaut: {N_SELECT_DEFAULT})"
        ),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "Forcer la reconstruction complète du cache.\n"
            "Re-fit le clustering et recalcule toutes les features.\n"
            "Utile si les données sources ont changé."
        ),
    )
    parser.add_argument(
        "--extend-horizon",
        action="store_true",
        help=(
            "Inclure M+1 après --end-month.\n"
            "Grâce à la règle du cutoff J7, les simulations mensuelles\n"
            "de M+1 sont disponibles au 7 du mois M, permettant de\n"
            "prédire un mois supplémentaire sans données futures."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help=(
            f"Répertoire racine des données (défaut: {DEFAULT_DATA_DIR})\n"
            "Structure attendue (fichier unique ou multi-fichiers annuels) :\n"
            "  <data-dir>/\n"
            "    prices/\n"
            "      prices.parquet           (ou prices_2020.parquet, ...)\n"
            "    costs/\n"
            "      costs.parquet            (ou costs_2020.parquet, ...)\n"
            "    sim_daily/\n"
            "      sim_daily_2020.parquet\n"
            "      sim_daily_2021.parquet\n"
            "    sim_monthly/\n"
            "      sim_monthly_2020.parquet\n"
            "      sim_monthly_2021.parquet\n"
        ),
    )
    return parser.parse_args()


def validate_args(args):
    try:
        datetime.strptime(args.start_month, "%Y-%m")
        datetime.strptime(args.end_month, "%Y-%m")
    except ValueError:
        raise ValueError(
            "Format YYYY-MM requis pour --start-month et --end-month\n"
            f"  Reçu : --start-month={args.start_month}"
            f" --end-month={args.end_month}"
        )
    if args.start_month > args.end_month:
        raise ValueError(
            f"--start-month ({args.start_month}) "
            f"doit être <= --end-month ({args.end_month})"
        )
    if not (N_SELECT_MIN <= args.n_select <= N_SELECT_MAX):
        raise ValueError(
            f"--n-select={args.n_select} hors bornes [{N_SELECT_MIN}, {N_SELECT_MAX}]"
        )


# ════════════════════════════════════════════════════════════════════
# DATA DIR VALIDATION
# ════════════════════════════════════════════════════════════════════
def resolve_parquet_files(directory: str, prefix: str) -> list[str]:
    """
    Résout les fichiers parquet dans un répertoire.
    Supporte :
      - Fichier unique  : prices.parquet
      - Multi-fichiers  : prices_2020.parquet, prices_2021.parquet, ...
    """
    single = os.path.join(directory, f"{prefix}.parquet")
    if os.path.exists(single):
        return [single]
    return sorted(glob(os.path.join(directory, f"{prefix}*.parquet")))


def validate_data_dir(data_dir: str) -> dict:
    """
    Vérifie la structure du data_dir et retourne les chemins validés.
    Supporte prix/coûts en fichier unique ou multi-fichiers annuels.
    """
    subdirs = {
        "prices": os.path.join(data_dir, "prices"),
        "costs": os.path.join(data_dir, "costs"),
        "sim_daily": os.path.join(data_dir, "sim_daily"),
        "sim_monthly": os.path.join(data_dir, "sim_monthly"),
    }
    missing_dirs = [
        f"  ❌ {k}/ : {v}" for k, v in subdirs.items() if not os.path.isdir(v)
    ]
    if missing_dirs:
        raise FileNotFoundError(
            f"Répertoires manquants dans '{data_dir}' :\n"
            + "\n".join(missing_dirs)
            + "\n\nStructure attendue :\n"
            + "  <data-dir>/prices/\n"
            + "  <data-dir>/costs/\n"
            + "  <data-dir>/sim_daily/\n"
            + "  <data-dir>/sim_monthly/"
        )

    price_files = resolve_parquet_files(subdirs["prices"], "prices")
    cost_files = resolve_parquet_files(subdirs["costs"], "costs")
    daily_files = sorted(
        glob(os.path.join(subdirs["sim_daily"], "sim_daily_*.parquet"))
    )
    monthly_files = sorted(
        glob(os.path.join(subdirs["sim_monthly"], "sim_monthly_*.parquet"))
    )

    errors = []
    if not price_files:
        errors.append(f"  ❌ Aucun prices*.parquet dans {subdirs['prices']}")
    if not cost_files:
        errors.append(f"  ❌ Aucun costs*.parquet dans {subdirs['costs']}")
    if not daily_files:
        errors.append(f"  ❌ Aucun sim_daily_*.parquet dans {subdirs['sim_daily']}")
    if not monthly_files:
        errors.append(f"  ❌ Aucun sim_monthly_*.parquet dans {subdirs['sim_monthly']}")
    if errors:
        raise FileNotFoundError("\n".join(errors))

    print(f"✅ Données validées : {data_dir}")
    print(f"   Prix        : {len(price_files)} fichier(s)")
    print(f"   Coûts       : {len(cost_files)} fichier(s)")
    print(f"   Sim daily   : {len(daily_files)} fichier(s)")
    print(f"   Sim monthly : {len(monthly_files)} fichier(s)\n")

    return {
        "price_files": price_files,
        "cost_files": cost_files,
        "daily_files": daily_files,
        "monthly_files": monthly_files,
    }


# ════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════
def shift_month(month_str: str, delta: int) -> str:
    dt = datetime.strptime(month_str, "%Y-%m")
    return (dt + relativedelta(months=delta)).strftime("%Y-%m")


def get_months_range(start: str, end: str) -> list[str]:
    months, current = [], start
    while current <= end:
        months.append(current)
        current = shift_month(current, 1)
    return months


def extract_years_from_files(files: list[str]) -> set[int]:
    years = set()
    for f in files:
        base = os.path.basename(f)
        for i in range(len(base) - 3):
            if base[i : i + 4].isdigit():
                year = int(base[i : i + 4])
                if 2000 <= year <= 2100:
                    years.add(year)
                    break
    return years


# ════════════════════════════════════════════════════════════════════
# AVAILABILITY CHECK
# ════════════════════════════════════════════════════════════════════
def get_available_months(data_paths: dict) -> set[str]:
    """
    Détermine les mois disponibles depuis les fichiers + cache méta.
    """
    years = extract_years_from_files(data_paths["monthly_files"])
    months = set()
    for y in years:
        for m in range(1, 13):
            months.add(f"{y}-{m:02d}")

    # Enrichit avec les mois déjà en cache
    if os.path.exists(CACHE_META):
        meta = pl.read_parquet(CACHE_META)
        months = months.union(set(meta["MONTH"].to_list()))

    return months


def check_and_report_availability(
    target_months: list[str],
    data_paths: dict,
) -> list[str]:
    """
    Vérifie la disponibilité de chaque mois demandé.
    Retourne les mois disponibles et émet un warning si partiel.
    """
    available_set = get_available_months(data_paths)
    available = [m for m in target_months if m in available_set]
    unavailable = [m for m in target_months if m not in available_set]

    if not unavailable:
        print(f"✅ Tous les {len(target_months)} mois disponibles.\n")
        return available

    if not available:
        raise ValueError(
            f"❌ Aucun mois disponible pour "
            f"{target_months[0]} → {target_months[-1]}\n"
            "   Vérifiez --data-dir et la période demandée."
        )

    warnings.warn(
        f"\n⚠️  PÉRIODE PARTIELLEMENT DISPONIBLE\n"
        f"   Demandé    : {target_months[0]} → {target_months[-1]}"
        f" ({len(target_months)} mois)\n"
        f"   Disponible : {available[0]} → {available[-1]}"
        f" ({len(available)} mois)\n"
        f"   Manquants  : {', '.join(unavailable)}\n"
        f"   ➜ Traitement des {len(available)} mois disponibles uniquement.",
        UserWarning,
        stacklevel=2,
    )
    return available


# ════════════════════════════════════════════════════════════════════
# FEATURE BUILDING
# ════════════════════════════════════════════════════════════════════
def load_price_cost(
    price_files: list[str],
    cost_files: list[str],
    filter_months: list[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Charge prix et coûts depuis un ou plusieurs fichiers parquet."""
    df_price = pl.concat(
        [pl.read_parquet(f) for f in price_files], how="diagonal_relaxed"
    )
    df_cost = pl.concat(
        [pl.read_parquet(f) for f in cost_files], how="diagonal_relaxed"
    )
    if filter_months:
        df_price = df_price.filter(
            pl.col("DATETIME").dt.strftime("%Y-%m").is_in(filter_months)
        )
        df_cost = df_cost.filter(pl.col("MONTH").is_in(filter_months))
    return df_price, df_cost


def build_price_feature_df(
    df_price: pl.DataFrame,
    offset: int = 1,
    cut_off: int = 7,
) -> pl.DataFrame:
    return (
        df_price.sort("DATETIME")
        .filter(pl.col("DATETIME").dt.day() <= cut_off)
        .group_by_dynamic(
            "DATETIME", every="1mo", group_by=["EID", "PEAKID"], start_by="window"
        )
        .agg(
            pl.col("PRICEREALIZED").mean().alias("AVG_PRICE_CUTOFF"),
            (pl.col("PRICEREALIZED").max() - pl.col("PRICEREALIZED").min()).alias(
                "PRICE_RANGE_CUTOFF"
            ),
            pl.col("PRICEREALIZED").std().alias("PRICE_VOLATILITY_CUTOFF"),
        )
        .with_columns(
            pl.col("DATETIME")
            .dt.offset_by(f"{offset}mo")
            .dt.strftime("%Y-%m")
            .alias("MONTH")
        )
        .select(
            [
                "EID",
                "PEAKID",
                "MONTH",
                "AVG_PRICE_CUTOFF",
                "PRICE_RANGE_CUTOFF",
                "PRICE_VOLATILITY_CUTOFF",
            ]
        )
    )


def build_cost_feature_df(
    df_cost: pl.DataFrame,
    offset: int = 1,
) -> pl.DataFrame:
    return (
        df_cost.with_columns(
            pl.col("MONTH")
            .str.to_date("%Y-%m")
            .dt.offset_by(f"{offset}mo")
            .dt.strftime("%Y-%m")
            .alias("MONTH")
        )
        .rename({"C": "COST_M"})
        .with_columns(pl.col("COST_M").fill_null(0))
        .select(["EID", "PEAKID", "MONTH", "COST_M"])
    )


def build_monthly_featured_df(filename: str) -> pl.DataFrame:
    feature_cols = [
        "ACTIVATIONLEVEL",
        "WINDIMPACT",
        "SOLARIMPACT",
        "HYDROIMPACT",
        "NONRENEWBALIMPACT",
        "EXTERNALIMPACT",
        "LOADIMPACT",
        "TRANSMISSIONOUTAGEIMPACT",
        "PSM",
    ]
    df = (
        pl.scan_parquet(filename)
        .sort("DATETIME")
        .group_by_dynamic(
            "DATETIME",
            every="1mo",
            group_by=["EID", "PEAKID", "SCENARIOID"],
            start_by="window",
        )
        .agg(
            [pl.col(c).mean().alias(f"{c}_M") for c in feature_cols]
            + [pl.col("PSM").std().alias("PSM_VOLATILITY_M")]
        )
        .with_columns(pl.col("DATETIME").dt.strftime("%Y-%m").alias("MONTH"))
        .select(
            ["EID", "PEAKID", "MONTH", "SCENARIOID"]
            + [f"{c}_M" for c in feature_cols]
            + ["PSM_VOLATILITY_M"]
        )
        .collect()
    )
    return df.pivot(
        values=[f"{c}_M" for c in feature_cols] + ["PSM_VOLATILITY_M"],
        index=["EID", "PEAKID", "MONTH"],
        on="SCENARIOID",
    )


def build_daily_featured_df(
    filename: str,
    offset: int = 1,
    cutoff: int = 7,
) -> pl.DataFrame:
    FCOLS = [
        "ACTIVATIONLEVEL",
        "WINDIMPACT",
        "SOLARIMPACT",
        "HYDROIMPACT",
        "NONRENEWBALIMPACT",
        "EXTERNALIMPACT",
        "LOADIMPACT",
        "TRANSMISSIONOUTAGEIMPACT",
        "PSD",
    ]
    df = (
        pl.scan_parquet(filename)
        .sort("DATETIME")
        .filter(pl.col("DATETIME").dt.day() <= cutoff)
        .group_by_dynamic(
            "DATETIME",
            every="1mo",
            group_by=["EID", "PEAKID", "SCENARIOID"],
            start_by="window",
        )
        .agg(
            [pl.col(c).mean().alias(f"{c}_DAILY_CUTOFF") for c in FCOLS]
            + [pl.col("PSD").std().alias("PSD_DAILY_VOLATILITY_CUTOFF")]
        )
        .with_columns(
            pl.col("DATETIME")
            .dt.offset_by(f"{offset}mo")
            .dt.strftime("%Y-%m")
            .alias("MONTH")
        )
        .select(
            ["EID", "PEAKID", "MONTH", "SCENARIOID"]
            + [f"{c}_DAILY_CUTOFF" for c in FCOLS]
            + ["PSD_DAILY_VOLATILITY_CUTOFF"]
        )
        .collect()
    )
    return df.pivot(
        values=[f"{c}_DAILY_CUTOFF" for c in FCOLS] + ["PSD_DAILY_VOLATILITY_CUTOFF"],
        index=["EID", "PEAKID", "MONTH"],
        on="SCENARIOID",
    )


def add_temporal_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        [
            pl.col("MONTH").str.to_date("%Y-%m").dt.month().alias("MONTH_NUM"),
            pl.col("MONTH").str.to_date("%Y-%m").dt.year().alias("YEAR"),
            (2 * np.pi * pl.col("MONTH").str.to_date("%Y-%m").dt.month() / 12)
            .sin()
            .alias("MONTH_SIN"),
            (2 * np.pi * pl.col("MONTH").str.to_date("%Y-%m").dt.month() / 12)
            .cos()
            .alias("MONTH_COS"),
            pl.col("MONTH").str.to_date("%Y-%m").dt.quarter().alias("QUARTER"),
        ]
    ).with_columns(
        [
            pl.when(pl.col("MONTH_NUM").is_in([12, 1, 2]))
            .then(0)
            .when(pl.col("MONTH_NUM").is_in([3, 4, 5]))
            .then(1)
            .when(pl.col("MONTH_NUM").is_in([6, 7, 8]))
            .then(2)
            .otherwise(3)
            .alias("SEASON_ENC"),
            pl.col("MONTH_NUM")
            .is_in([6, 7, 8, 12, 1, 2])
            .cast(pl.Int8)
            .alias("IS_PEAK_SEASON"),
        ]
    )


# ════════════════════════════════════════════════════════════════════
# EXTRACT FEATURES FOR ML
# ════════════════════════════════════════════════════════════════════
def extract_features_for_ml(
    df: pl.DataFrame,
    output_dir: str,
    n_lags: int = N_LAGS,
    n_clusters: int = N_CLUSTERS,
    is_training: bool = True,
) -> pl.DataFrame:
    """
    Enrichit le DataFrame avec des features avancées pour le ML.

    is_training=True  → fit scaler + kmeans, sauvegarde dans MODELS/
    is_training=False → charge scaler + kmeans existants (inférence)

    Anti-leakage :
      - Lags  : shift(k) → valeur de M-k (jamais M ou M+1)
      - Rolling : calculées sur shift(1) → commence à M-1
      - Clustering : profil moyen EID sur historique complet
    """
    models_dir = os.path.join(output_dir, "MODELS")

    if is_training:
        os.makedirs(models_dir, exist_ok=True)
    else:
        missing = [
            p
            for p in [
                os.path.join(models_dir, "cluster_scaler.pkl"),
                os.path.join(models_dir, "kmeans.pkl"),
            ]
            if not os.path.exists(p)
        ]
        if missing:
            raise FileNotFoundError(
                "Modèles manquants pour is_training=False :\n"
                + "\n".join(f"  ❌ {p}" for p in missing)
                + "\n  → Lancez d'abord avec is_training=True."
            )

    pdf = df.to_pandas().sort_values(["EID", "PEAKID", "MONTH"])
    original_cols = set(pdf.columns)

    # ── Bloc 1 : Lags ────────────────────────────────────────────────
    LAG_COLS = ["PROFIT", "PR", "COST", "PROFITABLE"]
    for col in LAG_COLS:
        for k in range(1, n_lags + 1):
            pdf[f"{col}_lag{k}"] = pdf.groupby(["EID", "PEAKID"])[col].shift(k)

    # ── Bloc 2 : Rolling stats ───────────────────────────────────────
    ROLLING_COLS = ["PROFIT", "PR", "COST", "PROFITABLE"]
    WINDOWS = [3, 6, 12]
    for col in ROLLING_COLS:
        shifted = pdf.groupby(["EID", "PEAKID"])[col].shift(1)
        for w in WINDOWS:
            pdf[f"{col}_roll_mean_{w}m"] = shifted.groupby(
                [pdf["EID"], pdf["PEAKID"]]
            ).transform(lambda x, w=w: x.rolling(w, min_periods=1).mean())
            pdf[f"{col}_roll_std_{w}m"] = shifted.groupby(
                [pdf["EID"], pdf["PEAKID"]]
            ).transform(lambda x, w=w: x.rolling(w, min_periods=1).std())
    for col in ["PROFIT", "PR"]:
        pdf[f"{col}_momentum"] = pdf[f"{col}_lag1"] - pdf[f"{col}_lag2"]

    # ── Bloc 3 : Clustering EID ──────────────────────────────────────
    cluster_features = [
        "PROFIT_roll_mean_12m",
        "PROFIT_roll_std_12m",
        "PROFITABLE_roll_mean_12m",
        "PR_roll_mean_12m",
        "COST_roll_mean_12m",
    ]
    eid_profile = (
        pdf.groupby(["EID", "PEAKID"])[cluster_features].mean().fillna(0).reset_index()
    )

    if is_training:
        scaler_cluster = StandardScaler()
        X_cluster = scaler_cluster.fit_transform(eid_profile[cluster_features])
        joblib.dump(scaler_cluster, os.path.join(models_dir, "cluster_scaler.pkl"))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        eid_profile["EID_CLUSTER"] = kmeans.fit_predict(X_cluster)
        joblib.dump(kmeans, os.path.join(models_dir, "kmeans.pkl"))
        print(f"   💾 Cluster scaler + KMeans → {models_dir}")
    else:
        scaler_cluster = joblib.load(os.path.join(models_dir, "cluster_scaler.pkl"))
        kmeans = joblib.load(os.path.join(models_dir, "kmeans.pkl"))
        X_cluster = scaler_cluster.transform(eid_profile[cluster_features])
        eid_profile["EID_CLUSTER"] = kmeans.predict(X_cluster)
        print(f"   ⚡ Cluster scaler + KMeans ← {models_dir}")

    pdf = pdf.merge(
        eid_profile[["EID", "PEAKID", "EID_CLUSTER"]], on=["EID", "PEAKID"], how="left"
    )

    # Distance au centroïde (vectorisée)
    cluster_centers = scaler_cluster.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(cluster_centers, columns=cluster_features)
    feat_vals = pdf[cluster_features].fillna(0).values
    cluster_ids = pdf["EID_CLUSTER"].fillna(0).astype(int).values
    center_vals = centers_df.values[cluster_ids]
    pdf["CLUSTER_DISTANCE"] = np.sqrt(((feat_vals - center_vals) ** 2).sum(axis=1))

    # ── Bloc 4 : Interactions ────────────────────────────────────────
    psm_cols = [c for c in pdf.columns if "PSM_M_" in c and "VOLATILITY" not in c]
    if psm_cols:
        psm = pdf[psm_cols]
        mean_psm = psm.mean(axis=1)
        std_psm = psm.std(axis=1).replace(0, np.nan)
        pdf["PSM_SHARPE"] = np.where(std_psm < 1e-6, -mean_psm, -mean_psm / std_psm)
        pdf["PSM_SCENARIO_SPREAD"] = psm.max(axis=1) - psm.min(axis=1)
        if "COST_M" in pdf.columns:
            pdf["PSM_MEAN_X_COST"] = mean_psm.abs() * pdf["COST_M"]

    if "AVG_PRICE_CUTOFF" in pdf.columns and "PRICE_VOLATILITY_CUTOFF" in pdf.columns:
        pdf["PRICE_X_VOLATILITY"] = (
            pdf["AVG_PRICE_CUTOFF"] * pdf["PRICE_VOLATILITY_CUTOFF"]
        )

    if "COST_lag1" in pdf.columns:
        pdf["PR_COST_RATIO_lag1"] = np.where(
            pdf["COST_lag1"].abs() > 1e-6,
            pdf["PR_lag1"] / pdf["COST_lag1"],
            np.nan,
        )

    def compute_streak(x):
        shifted = x.shift(1)
        groups = (shifted != shifted.shift(1)).cumsum()
        return shifted.groupby(groups).cumcount()

    pdf["PROFITABLE_STREAK"] = pdf.groupby(["EID", "PEAKID"])["PROFITABLE"].transform(
        compute_streak
    )

    # ── Bloc 5 : Ratios ──────────────────────────────────────────────
    pdf["PROFIT_VS_EID_MEAN"] = np.where(
        pdf["PROFIT_roll_mean_12m"].abs() > 1e-6,
        pdf["PROFIT_lag1"] / pdf["PROFIT_roll_mean_12m"],
        np.nan,
    )
    monthly_pr_mean = pdf.groupby("MONTH")["PR"].transform("mean")
    pdf["PR_VS_MARKET"] = np.where(
        monthly_pr_mean.abs() > 1e-6,
        pdf["PR"] / monthly_pr_mean,
        np.nan,
    )
    if "COST_M" in pdf.columns:
        pdf["COST_VS_EID_MEAN"] = np.where(
            pdf["COST_roll_mean_12m"].abs() > 1e-6,
            pdf["COST_M"] / pdf["COST_roll_mean_12m"],
            np.nan,
        )

    new_features = [c for c in pdf.columns if c not in original_cols]
    print(f"   ✅ {len(new_features)} nouvelles features ML ajoutées")
    return pl.from_pandas(pdf)


# ════════════════════════════════════════════════════════════════════
# FULL CACHE — build once, reuse forever
# ════════════════════════════════════════════════════════════════════
def build_full_cache(data_paths: dict) -> pl.DataFrame:
    """
    Construit dataset.parquet depuis TOUS les fichiers disponibles.
    Inclut : temporal features + ML features (clustering fit sur tout).
    Sauvegarde dans CACHE_DIR/dataset.parquet.
    """
    print("🔨 Construction du cache complet → dataset.parquet ...")
    os.makedirs(CACHE_DIR, exist_ok=True)

    all_years = extract_years_from_files(data_paths["monthly_files"])
    print(f"   Années détectées : {sorted(all_years)}")

    print("   ⏳ Chargement prix et coûts (complet)...")
    df_price, df_cost = load_price_cost(
        data_paths["price_files"],
        data_paths["cost_files"],
        filter_months=None,
    )

    df_price_feat = build_price_feature_df(df_price, OFFSET, CUTOFF_DAY)
    df_cost_feat = build_cost_feature_df(df_cost, OFFSET)

    print(f"   ⏳ Features daily ({len(data_paths['daily_files'])} fichiers)...")
    daily_dfs = []
    for f in data_paths["daily_files"]:
        daily_dfs.append(build_daily_featured_df(f, OFFSET, CUTOFF_DAY))
        gc.collect()
    daily_feat = pl.concat(daily_dfs, how="diagonal_relaxed")

    print(f"   ⏳ Features monthly ({len(data_paths['monthly_files'])} fichiers)...")
    monthly_dfs = []
    for f in data_paths["monthly_files"]:
        monthly_dfs.append(build_monthly_featured_df(f))
        gc.collect()
    monthly_feat = pl.concat(monthly_dfs, how="diagonal_relaxed")

    print("   ⏳ Assemblage final...")
    full_df = (
        monthly_feat.join(df_price_feat, on=["EID", "PEAKID", "MONTH"], how="left")
        .join(df_cost_feat, on=["EID", "PEAKID", "MONTH"], how="left")
        .join(daily_feat, on=["EID", "PEAKID", "MONTH"], how="left")
    )

    full_df = add_temporal_features(full_df)

    # Fit clustering sur le dataset complet → MODELS/
    print("   ⏳ Extraction features ML (fit clustering)...")
    full_df = extract_features_for_ml(
        df=full_df,
        output_dir=OUTPUT_DIR,
        n_lags=N_LAGS,
        n_clusters=N_CLUSTERS,
        is_training=True,
    )

    full_df.write_parquet(CACHE_FILE)
    print(f"   💾 Cache     : {CACHE_FILE}")

    meta = pl.DataFrame({"MONTH": full_df["MONTH"].unique().sort().to_list()})
    meta.write_parquet(CACHE_META)
    months = meta["MONTH"].to_list()
    print(
        f"   💾 Méta      : {CACHE_META}"
        f" ({len(meta)} mois : {months[0]} → {months[-1]})\n"
    )

    return full_df


def get_inference_dataset(
    target_months: list[str],
    data_paths: dict,
    use_cache: bool = True,
) -> pl.DataFrame:
    """
    Charge dataset.parquet ou TRAIN/dataset.parquet si disponible.
    Filtre ensuite sur les target_months.

    Priorité:
    1. TRAIN/dataset.parquet (contient toutes les features ML engineered)
    2. CACHE/dataset.parquet (contient base features)
    3. Reconstruit depuis données brutes
    """
    train_file = os.path.join(TRAINING_DIR, "dataset.parquet")

    if use_cache and os.path.exists(train_file):
        print(f"⚡ Chargement TRAIN dataset → {train_file}")
        full_df = pl.read_parquet(train_file)
    elif use_cache and os.path.exists(CACHE_FILE):
        print(f"⚡ Chargement cache → {CACHE_FILE}")
        full_df = pl.read_parquet(CACHE_FILE)
    else:
        full_df = build_full_cache(data_paths)

    filtered = full_df.filter(pl.col("MONTH").is_in(target_months))
    print(
        f"✅ Dataset filtré : {len(filtered):,} triplets"
        f" sur {len(target_months)} mois\n"
    )
    return filtered


# ════════════════════════════════════════════════════════════════════
# MODEL LOADING & PREDICTION
# ════════════════════════════════════════════════════════════════════
def load_models(n_folds: int = 5) -> tuple:
    """Charge les modèles LightGBM + scalers depuis MODELS_DIR."""
    clf_models, reg_models, reg_scalers = [], [], []
    missing = []

    for fold in range(1, n_folds + 1):
        for name, lst in [
            (f"lgbm_clf_fold_{fold}.pkl", clf_models),
            (f"lgbm_reg_fold_{fold}.pkl", reg_models),
            (f"lgbm_reg_scaler_fold_{fold}.pkl", reg_scalers),
        ]:
            path = os.path.join(MODELS_DIR, name)
            if os.path.exists(path):
                lst.append(joblib.load(path))
            else:
                missing.append(f"  ❌ {path}")

    if missing:
        raise FileNotFoundError(
            "Modèles manquants :\n"
            + "\n".join(missing)
            + "\n  → Lancez la phase d'entraînement avant l'inférence."
        )

    fold_results_path = os.path.join(MODELS_DIR, "fold_results.pkl")
    if not os.path.exists(fold_results_path):
        raise FileNotFoundError(
            f"❌ fold_results.pkl introuvable : {fold_results_path}"
        )
    fold_results = joblib.load(fold_results_path)
    aucs = [r["auc"] for r in fold_results]

    print(
        f"✅ {n_folds} modèles chargés"
        f" — Mean AUC : {np.mean(aucs):.4f}"
        f" ± {np.std(aucs):.4f}"
    )
    return clf_models, reg_models, reg_scalers, aucs


def predict_ensemble(
    clf_models: list,
    reg_models: list,
    reg_scalers: list,
    aucs: list,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Ensemble pondéré par AUC.
    Retourne (proba_profitable, expected_profit).
    """
    weights = np.array(aucs) / np.sum(aucs)

    probas = np.stack(
        [m.predict_proba(X)[:, 1] * w for m, w in zip(clf_models, weights)]
    ).sum(axis=0)

    profits = np.stack(
        [
            scaler.inverse_transform(m.predict(X).reshape(-1, 1)).ravel() * w
            for m, scaler, w in zip(reg_models, reg_scalers, weights)
        ]
    ).sum(axis=0)

    return probas, profits


# ════════════════════════════════════════════════════════════════════
# OUTPUT SELECTION
# ════════════════════════════════════════════════════════════════════
def select_opportunities(
    df: pd.DataFrame,
    n_select: int,
) -> pd.DataFrame:
    """
    Pour chaque TARGET_MONTH :
      1. Filtre PRED_PROFITABLE == 1
      2. Trie par RANKING_SCORE desc
      3. Sélectionne min(n_select, disponibles) opportunités
      4. Complète jusqu'à N_SELECT_MIN si insuffisant
      5. Garantit l'unicité (TARGET_MONTH, PEAK_TYPE, EID)
    """
    results = []

    for month, group in df.groupby("TARGET_MONTH"):
        profitable = (
            group[group["PRED_PROFITABLE"] == 1]
            .sort_values("RANKING_SCORE", ascending=False)
            .drop_duplicates(subset=["TARGET_MONTH", "PEAK_TYPE", "EID"])
        )
        n_avail = len(profitable)

        if n_avail < N_SELECT_MIN:
            print(
                f"⚠️  {month} : seulement {n_avail} profitables"
                f" → complétion jusqu'à {N_SELECT_MIN}"
            )
            complement = (
                group[group["PRED_PROFITABLE"] == 0]
                .sort_values("PROBA_PROFITABLE", ascending=False)
                .drop_duplicates(subset=["TARGET_MONTH", "PEAK_TYPE", "EID"])
                .head(N_SELECT_MIN - n_avail)
            )
            profitable = pd.concat([profitable, complement])

        results.append(profitable.head(n_select))

    return pd.concat(results, ignore_index=True)


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════
def main():
    args = parse_args()
    validate_args(args)

    print(f"\n{'=' * 60}")
    print(f"  Pipeline Opportunités — MAG Challenge")
    print(f"{'=' * 60}")
    print(f"  Période        : {args.start_month} → {args.end_month}")
    print(f"  Extend horizon : {'✅ +1 mois' if args.extend_horizon else '❌'}")
    print(f"  N-select       : {args.n_select} / mois")
    print(f"  Data dir       : {args.data_dir}")
    print(f"  Cache          : {'🔨 rebuild' if args.no_cache else '⚡ load'}")
    print(f"{'=' * 60}\n")

    # ── 1. Init répertoires ──────────────────────────────────────────
    init_directories()

    # ── 2. Validation données ────────────────────────────────────────
    data_paths = validate_data_dir(args.data_dir)

    # ── 3. Période cible ─────────────────────────────────────────────
    # --extend-horizon : la règle du cutoff J7 permet de prédire M+1
    # sans données supplémentaires car les sim mensuelles M+1 sont
    # produites avant le 7 du mois M.
    effective_end = (
        shift_month(args.end_month, OFFSET) if args.extend_horizon else args.end_month
    )
    target_months = get_months_range(args.start_month, effective_end)

    if args.extend_horizon:
        extra = shift_month(args.end_month, OFFSET)
        print(f"🔭 Horizon étendu : prédiction incluse pour {extra}\n")

    # ── 4. Vérification disponibilité ────────────────────────────────
    target_months = check_and_report_availability(target_months, data_paths)
    if not target_months:
        print("❌ Aucun mois à traiter. Arrêt.")
        return

    print(
        f"📅 Mois traités : {target_months[0]} → {target_months[-1]}"
        f" ({len(target_months)} mois)\n"
    )

    # ── 5. Dataset depuis cache unifié ───────────────────────────────
    # dataset.parquet contient déjà :
    #   - Features mensuelles (sim monthly + prix + coûts)
    #   - Features daily cutoff (J1-J7)
    #   - Features temporelles (sin/cos, saison, trimestre)
    #   - Features ML (lags, rolling, clusters, interactions, ratios)
    inference_df = get_inference_dataset(
        target_months=target_months,
        data_paths=data_paths,
        use_cache=not args.no_cache,
    )

    # ── 6. Modèles ───────────────────────────────────────────────────
    print("⏳ Chargement des modèles LightGBM...")
    clf_models, reg_models, reg_scalers, aucs = load_models(n_folds=5)

    # ── 7. Prédiction ────────────────────────────────────────────────
    print("\n⏳ Prédiction en cours...")
    inf_pd = inference_df.to_pandas()
    feature_cols = [c for c in inf_pd.columns if c not in EXCLUDE_COLS]

    # Colonnes manquantes → 0 (robustesse si cache partiel)
    for col in feature_cols:
        if col not in inf_pd.columns:
            inf_pd[col] = 0.0

    X = inf_pd[feature_cols]
    proba, exp_profit = predict_ensemble(clf_models, reg_models, reg_scalers, aucs, X)

    inf_pd["PROBA_PROFITABLE"] = proba
    inf_pd["EXPECTED_PROFIT"] = exp_profit
    inf_pd["PRED_PROFITABLE"] = (proba > 0.5).astype(int)

    # Score de ranking : PROBA × E[PROFIT]
    # → discrimine à la fois la probabilité et la magnitude
    inf_pd["RANKING_SCORE"] = inf_pd["PROBA_PROFITABLE"] * inf_pd[
        "EXPECTED_PROFIT"
    ].clip(lower=0)

    inf_pd["TARGET_MONTH"] = inf_pd["MONTH"]
    inf_pd["PEAK_TYPE"] = inf_pd["PEAKID"].map({1: "ON", 0: "OFF"})

    # ── 8. Sélection par mois ────────────────────────────────────────
    print(f"\n⏳ Sélection des opportunités ({args.n_select}/mois)...")
    results = select_opportunities(inf_pd, n_select=args.n_select)
    per_month = results.groupby("TARGET_MONTH").size()

    # ── 9. Validation contraintes du challenge ───────────────────────
    dupes = results.duplicated(subset=["TARGET_MONTH", "PEAK_TYPE", "EID"]).sum()
    assert dupes == 0, f"❌ {dupes} doublon(s) détecté(s) dans le fichier de sortie"
    assert (per_month >= N_SELECT_MIN).all(), (
        f"❌ Mois avec < {N_SELECT_MIN} opportunités :\n"
        f"{per_month[per_month < N_SELECT_MIN]}"
    )
    assert (per_month <= N_SELECT_MAX).all(), (
        f"❌ Mois avec > {N_SELECT_MAX} opportunités :\n"
        f"{per_month[per_month > N_SELECT_MAX]}"
    )

    # ── 10. Export CSV ───────────────────────────────────────────────
    # Format requis : TARGET_MONTH, PEAK_TYPE, EID
    output_cols = ["TARGET_MONTH", "PEAK_TYPE", "EID"]
    results[output_cols].to_csv(OUTPUT_CSV, index=False)

    # ── Rapport final ────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    if args.extend_horizon:
        extra = shift_month(args.end_month, OFFSET)
        if extra in results["TARGET_MONTH"].values:
            print(f"🔭 Mois hors horizon inclus : {extra}")

    # Mois demandés mais non disponibles
    all_requested = get_months_range(args.start_month, effective_end)
    missing_months = [m for m in all_requested if m not in target_months]
    if missing_months:
        print(f"⚠️  Mois non traités (données manquantes) : {', '.join(missing_months)}")

    print(f"✅ {len(results):,} opportunités générées")
    print(
        f"   Mois couverts : {len(target_months)}"
        f" | Moy/mois : {per_month.mean():.1f}"
        f" | Min : {per_month.min()}"
        f" | Max : {per_month.max()}"
    )
    print(f"✅ Fichier de sortie : {OUTPUT_CSV}")
    print(f"{'=' * 60}\n")
    print("Aperçu des 15 premières lignes :")
    print(results[output_cols].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
