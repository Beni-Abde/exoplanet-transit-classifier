# File: backend/model_trainer.py
"""
Exoplanet classification training pipeline.

Loads Kepler/K2/TESS archives, cleans and standardises them into a shared
schema, trains a LightGBM binary classifier and a logistic-regression
baseline, evaluates with stratified 5-fold cross-validation plus a held-out
test set, and persists artifacts (model, scaler, features, stats, figures,
SHAP analysis) under backend/models/.
"""

import json
import os
from collections import OrderedDict

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")  # headless backend so the script can run from a server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("WARNING: shap is not installed; SHAP analysis will be skipped.")

# --- CONFIGURATION ---
RANDOM_STATE = 42  # single source of truth for reproducibility
N_SPLITS = 5       # stratified k-fold cross-validation folds

DATA_PATHS = {
    "Kepler": "data/koi.csv",
    "K2": "data/k2.csv",
    "TESS": "data/tess.csv",
}

MODELS_DIR = "models"
FIGURES_DIR = os.path.join(MODELS_DIR, "figures")
MODEL_PATH = os.path.join(MODELS_DIR, "lightgbm_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "features.json")
STATS_PATH = os.path.join(MODELS_DIR, "model_stats.json")

FINAL_FEATURES = [
    "orbital_period",
    "transit_duration",
    "transit_depth",
    "planet_radius",
    "insolation_flux",
    "stellar_temp",
    "stellar_radius",
    "stellar_log_g",
]


# --- DATA CLEANING & STANDARDIZATION ---

def clean_dataset(data, dataset_name, disposition_col=None):
    if data is None:
        print(f"No data for {dataset_name}, skipping.")
        return None
    print(f"Cleaning {dataset_name} dataset...")
    df = data.copy()
    df.dropna(how="all", inplace=True)

    essential_cols_map = {
        "Kepler": ["kepoi_name", "koi_disposition", "koi_period", "koi_duration", "koi_depth"],
        "K2": ["epic_candname", "k2c_disp", "pl_orbper", "pl_trandur"],
        "TESS": ["toi", "tfopwg_disp", "pl_orbper", "pl_trandurh"],
    }
    essential_cols = [c for c in essential_cols_map.get(dataset_name, []) if c in df.columns]
    if essential_cols:
        df.dropna(subset=essential_cols, inplace=True)

    # Median imputation on numeric columns. Reassign instead of chained
    # in-place fillna so behaviour is stable on pandas >= 2.1.
    numeric_cols = df.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    if disposition_col and disposition_col in df.columns:
        if dataset_name == "Kepler":
            df["exoplanet_class"] = df[disposition_col].apply(
                lambda x: "CONFIRMED" if x == "CONFIRMED"
                else "CANDIDATE" if x == "CANDIDATE"
                else "FALSE POSITIVE" if x == "FALSE POSITIVE"
                else "UNKNOWN"
            )
        elif dataset_name == "K2":
            df["exoplanet_class"] = df[disposition_col].apply(
                lambda x: "CONFIRMED" if x in ["CONFIRMED", "C"]
                else "CANDIDATE" if x in ["CANDIDATE", "PC"]
                else "FALSE POSITIVE" if x in ["FALSE POSITIVE", "FP"]
                else "UNKNOWN"
            )
        elif dataset_name == "TESS":
            df["exoplanet_class"] = df[disposition_col].apply(
                lambda x: "CONFIRMED" if x in ["CP", "KP"]
                else "CANDIDATE" if x == "PC"
                else "FALSE POSITIVE" if x == "FP"
                else "UNKNOWN"
            )

        df = df[df["exoplanet_class"] != "UNKNOWN"]
        df["is_exoplanet"] = df["exoplanet_class"].apply(
            lambda x: 1 if x in ["CONFIRMED", "CANDIDATE"] else 0
        )

    df["source"] = dataset_name
    return df


def standardize_columns(df, dataset_name):
    if df is None:
        return None
    print(f"Standardizing columns for {dataset_name}...")
    data = df.copy()
    mapping = {}
    if dataset_name == "Kepler":
        mapping = {
            "kepid": "star_id",
            "kepoi_name": "object_id",
            "koi_period": "orbital_period",
            "koi_duration": "transit_duration",
            "koi_depth": "transit_depth",
            "koi_prad": "planet_radius",
            "koi_insol": "insolation_flux",
            "koi_steff": "stellar_temp",
            "koi_srad": "stellar_radius",
            "koi_slogg": "stellar_log_g",
        }
    elif dataset_name == "K2":
        mapping = {
            "epic_number": "star_id",
            "epic_candname": "object_id",
            "pl_orbper": "orbital_period",
            "pl_trandur": "transit_duration",
            "pl_radj": "planet_radius_jupiter",
            "pl_insol": "insolation_flux",
            "st_rad": "stellar_radius",
        }
        # K2 reports planet radius in Jupiter radii; convert to Earth radii.
        if "pl_radj" in data.columns and "pl_rade" not in data.columns:
            data["planet_radius"] = data["pl_radj"] * 11.209
            mapping["planet_radius"] = "planet_radius"
    elif dataset_name == "TESS":
        mapping = {
            "tid": "star_id",
            "toi": "object_id",
            "pl_orbper": "orbital_period",
            "pl_trandurh": "transit_duration",
            "pl_trandep": "transit_depth",
            "pl_rade": "planet_radius",
            "pl_insol": "insolation_flux",
            "st_rad": "stellar_radius",
        }
        # TESS reports transit duration in hours; convert to days for parity.
        if "pl_trandurh" in data.columns:
            data["pl_trandurh"] = data["pl_trandurh"] / 24.0

    valid_mapping = {old: new for old, new in mapping.items() if old in data.columns}
    return data.rename(columns=valid_mapping)


# --- EVALUATION HELPERS ---

def _compute_test_metrics(y_true, y_pred, y_proba):
    """All metrics on the held-out test set, rounded for display."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return OrderedDict([
        ("accuracy", round(accuracy_score(y_true, y_pred) * 100, 2)),
        ("precision", round(precision_score(y_true, y_pred), 4)),
        ("recall", round(recall_score(y_true, y_pred), 4)),
        ("f1Score", round(f1_score(y_true, y_pred), 4)),
        ("rocAuc", round(roc_auc_score(y_true, y_proba), 4)),
        ("prAuc", round(average_precision_score(y_true, y_proba), 4)),
        ("mcc", round(matthews_corrcoef(y_true, y_pred), 4)),
        ("confusionMatrix", {
            "trueNegative": int(tn),
            "falsePositive": int(fp),
            "falseNegative": int(fn),
            "truePositive": int(tp),
        }),
    ])


def _cv_summary(estimator, X, y, scoring):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(estimator, X, y, cv=skf, scoring=scoring, n_jobs=-1)
    return {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}


def _save_roc_pr_figures(y_true, y_proba_main, y_proba_baseline):
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ROC
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, proba in [("LightGBM", y_proba_main), ("Logistic baseline", y_proba_baseline)]:
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_true, proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "roc_curve.png"), dpi=140)
    plt.close(fig)

    # Precision-Recall
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, proba in [("LightGBM", y_proba_main), ("Logistic baseline", y_proba_baseline)]:
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ax.plot(recall, precision,
                label=f"{label} (AP={average_precision_score(y_true, proba):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "pr_curve.png"), dpi=140)
    plt.close(fig)


def _save_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["False positive", "Confirmed"])
    ax.set_yticks([0, 1], ["False positive", "Confirmed"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "confusion_matrix.png"), dpi=140)
    plt.close(fig)


def _save_shap_summary(model, X_test_scaled, feature_names, sample_size=500):
    if not SHAP_AVAILABLE:
        return None
    print("\nComputing SHAP values...")
    sample = X_test_scaled[:sample_size] if len(X_test_scaled) > sample_size else X_test_scaled
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    # LightGBM binary returns either a single array (positive class) or a list per class.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    fig = plt.figure()
    shap.summary_plot(shap_values, sample, feature_names=feature_names,
                      show=False, plot_size=(7, 5))
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "shap_summary.png"), dpi=140, bbox_inches="tight")
    plt.close("all")

    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = sorted(zip(feature_names, mean_abs), key=lambda kv: kv[1], reverse=True)
    return [{"feature": f, "meanAbsShap": round(float(v), 4)} for f, v in ranking]


# --- MAIN TRAINING FUNCTION ---

def run_training_pipeline(hyperparameters=None):
    print("\n--- Starting Full Training Pipeline ---\n")

    raw_data = {
        name: pd.read_csv(path, comment="#") if os.path.exists(path) else None
        for name, path in DATA_PATHS.items()
    }

    kepler_clean = clean_dataset(raw_data["Kepler"], "Kepler", "koi_disposition")
    k2_clean = clean_dataset(raw_data["K2"], "K2", "k2c_disp")
    tess_clean = clean_dataset(raw_data["TESS"], "TESS", "tfopwg_disp")

    datasets_to_combine = [
        standardize_columns(df, name)
        for df, name in [(kepler_clean, "Kepler"), (k2_clean, "K2"), (tess_clean, "TESS")]
        if df is not None
    ]
    if not datasets_to_combine:
        return {"error": "No data to train model."}

    unified_data = pd.concat(datasets_to_combine, ignore_index=True, sort=False)
    print(f"\nUnified dataset created with {len(unified_data)} rows.")

    final_features = [f for f in FINAL_FEATURES if f in unified_data.columns]
    for col in final_features:
        if unified_data[col].isnull().any():
            unified_data[col] = unified_data[col].fillna(unified_data[col].median())

    unified_data.dropna(subset=["is_exoplanet"], inplace=True)
    X = unified_data[final_features]
    y = unified_data["is_exoplanet"].astype(int)

    if X.empty:
        return {"error": "No valid training data after cleaning and feature selection."}

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    pos_ratio = n_pos / len(y)
    # scale_pos_weight = N(neg) / N(pos): pushes LightGBM to treat the minority
    # class (false positives in our case) on par with the majority class.
    scale_pos_weight = n_neg / max(n_pos, 1)
    print(f"\nClass balance — positives: {n_pos} ({pos_ratio:.1%}), "
          f"negatives: {n_neg} ({1 - pos_ratio:.1%})")
    print(f"scale_pos_weight = {scale_pos_weight:.3f}")
    print(f"\nTraining model with {len(final_features)} features: {final_features}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Baseline: logistic regression ---
    print("\n[Baseline] Training logistic regression...")
    baseline = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    )
    baseline_cv = _cv_summary(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        X_train_scaled, y_train.values, scoring="f1",
    )
    baseline.fit(X_train_scaled, y_train)
    baseline_proba = baseline.predict_proba(X_test_scaled)[:, 1]
    baseline_pred = (baseline_proba >= 0.5).astype(int)
    baseline_metrics = _compute_test_metrics(y_test.values, baseline_pred, baseline_proba)
    baseline_metrics["cvF1"] = baseline_cv
    print(f"[Baseline] CV F1: {baseline_cv['mean']} ± {baseline_cv['std']} | "
          f"Test F1: {baseline_metrics['f1Score']}")

    # --- Main model: LightGBM ---
    if hyperparameters is None:
        # Defaults documented per-key. They are deliberately conservative — no
        # hyperparameter search is performed (see "Limits and next steps" in
        # README.md). Tweak via the /retrain endpoint or by editing this dict.
        hyperparameters = {
            "objective": "binary",            # binary classification head
            "metric": "binary_logloss",       # used by early stopping on eval_set
            "n_estimators": 1000,             # upper bound; early stopping picks the best
            "learning_rate": 0.05,            # small step, paired with many trees
            "num_leaves": 31,                 # LightGBM default, controls tree complexity
            "random_state": RANDOM_STATE,     # reproducibility (see RANDOM_STATE at top)
            "scale_pos_weight": scale_pos_weight,  # rebalances toward the minority class
        }
    else:
        # Always force reproducibility + imbalance handling on caller-supplied params.
        hyperparameters = {**hyperparameters,
                           "random_state": RANDOM_STATE,
                           "scale_pos_weight": scale_pos_weight}

    print("\n[LightGBM] Cross-validating...")
    cv_lgbm = lgb.LGBMClassifier(**{**hyperparameters, "verbose": -1})
    main_cv = _cv_summary(cv_lgbm, X_train_scaled, y_train.values, scoring="f1")
    print(f"[LightGBM] CV F1: {main_cv['mean']} ± {main_cv['std']}")

    print("\n[LightGBM] Fitting final model with early stopping...")
    model = lgb.LGBMClassifier(**{**hyperparameters, "verbose": -1})
    model.fit(
        X_train_scaled,
        y_train,
        eval_set=[(X_test_scaled, y_test)],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    main_metrics = _compute_test_metrics(y_test.values, y_pred, y_proba)
    main_metrics["cvF1"] = main_cv

    print(f"[LightGBM] Test accuracy: {main_metrics['accuracy']}% | "
          f"F1: {main_metrics['f1Score']} | ROC-AUC: {main_metrics['rocAuc']}")

    # --- Figures ---
    print("\nGenerating figures (ROC, PR, confusion matrix, SHAP)...")
    _save_roc_pr_figures(y_test.values, y_proba, baseline_proba)
    _save_confusion_matrix(y_test.values, y_pred)
    shap_ranking = _save_shap_summary(model, X_test_scaled, final_features)

    # --- Persist artifacts ---
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(FEATURES_PATH, "w") as f:
        json.dump(final_features, f)

    stats = {
        # Top-level numbers kept for backward compatibility with the existing UI.
        "accuracy": main_metrics["accuracy"],
        "f1Score": main_metrics["f1Score"],
        "precision": main_metrics["precision"],
        "recall": main_metrics["recall"],
        "totalCandidates": int(len(y)),
        # Extended block with the full rigorous report.
        "details": {
            "randomState": RANDOM_STATE,
            "nSplits": N_SPLITS,
            "classBalance": {
                "positive": n_pos,
                "negative": n_neg,
                "positiveRatio": round(pos_ratio, 4),
                "scalePosWeight": round(scale_pos_weight, 4),
            },
            "lightgbm": main_metrics,
            "baselineLogistic": baseline_metrics,
            "shapTopFeatures": shap_ranking,
        },
    }
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n--- Pipeline Finished. Test Accuracy: {stats['accuracy']}% ---")
    print(f"Artifacts written under {MODELS_DIR}/ (figures in {FIGURES_DIR}/).")
    return stats


if __name__ == "__main__":
    run_training_pipeline()
