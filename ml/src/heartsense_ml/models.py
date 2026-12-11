"""Candidate models and their Optuna hyper-parameter search spaces."""
from __future__ import annotations

import optuna
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import MONOTONE, SEED

LGBM_THREADS = 4  # Apple-silicon performance cores; more threads slows LightGBM down here

DISPLAY_NAMES = {
    "logreg": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "mlp": "MLP (neural net)",
    "ensemble": "Ensemble (top-3 avg)",
    "unconstrained": "Unconstrained (ablation)",
}

# Number of Optuna trials per model (scaled by --trial-scale on the CLI).
DEFAULT_TRIALS = {"logreg": 15, "random_forest": 25, "xgboost": 50,
                  "lightgbm": 50, "catboost": 30, "mlp": 15}

TREE_MODELS = {"random_forest", "xgboost", "lightgbm", "catboost"}


def suggest_params(name: str, trial: optuna.Trial) -> dict:
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 10, log=True)}
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "max_depth": trial.suggest_int("max_depth", 6, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
            "gamma": trial.suggest_float("gamma", 0, 5),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
        }
    if name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 300, 1000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
        }
    if name == "mlp":
        width = trial.suggest_categorical("width", [32, 64, 128])
        layers = trial.suggest_int("layers", 1, 3)
        return {
            "hidden_layer_sizes": tuple([width] * layers),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        }
    raise KeyError(name)


def monotone_vector(features: list[str]) -> list[int]:
    return [MONOTONE.get(f, 0) for f in features]


def build(name: str, params: dict, features: list[str] | None = None, monotone: bool = True):
    """Build an unfitted model. Gradient-boosting models get clinical monotonic
    constraints (see config.MONOTONE) unless monotone=False."""
    params = dict(params)
    mono = monotone_vector(features) if (monotone and features) else None
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED, **params))
    if name == "random_forest":
        return RandomForestClassifier(n_jobs=-1, random_state=SEED, **params)
    if name == "xgboost":
        if mono:
            params["monotone_constraints"] = "(" + ",".join(map(str, mono)) + ")"
        return XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=-1,
                             random_state=SEED, **params)
    if name == "lightgbm":
        if mono:
            params["monotone_constraints"] = mono
            params["monotone_constraints_method"] = "advanced"
        return LGBMClassifier(random_state=SEED, n_jobs=LGBM_THREADS, verbose=-1, **params)
    if name == "catboost":
        if mono:
            params["monotone_constraints"] = mono
        return CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=-1,
                                  allow_writing_files=False, **params)
    if name == "mlp":
        if "width" in params:  # raw Optuna params -> sklearn params
            params["hidden_layer_sizes"] = tuple([params.pop("width")] * params.pop("layers"))
        return make_pipeline(StandardScaler(), MLPClassifier(
            max_iter=300, early_stopping=True, random_state=SEED, **params))
    raise KeyError(name)
