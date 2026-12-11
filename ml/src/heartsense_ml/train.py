"""End-to-end training + evaluation.

    python -m heartsense_ml.train                 # full run
    python -m heartsense_ml.train --trial-scale 0.1 --models lightgbm logreg   # quick smoke run

Protocol (all seeded with config.SEED):
 1. Clean the data, fixed stratified 85/15 dev/test split (saved to disk).
 2. Tune each model with Optuna (TPE), objective = mean 5-fold CV ROC-AUC on dev.
 3. Out-of-fold (OOF) predictions with the tuned params -> CV AUC mean +- SD.
    The ensemble averages the OOF probabilities of the top-3 single models.
 4. Refit every tuned model on all of dev, evaluate once on the test set.
 5. Ship the single model with the best CV AUC (simpler to explain with SHAP);
    the ensemble is reported for comparison, with a note if it wins by >= 0.002.
 6. Isotonic calibration fitted on the shipped model's OOF dev predictions.
 7. Feature-set ablation (full / no labs / no BP / profile only) with the
    shipped model family; one calibrated model per feature set is saved so the
    app can still predict when blood pressure or labs are missing.
 8. AHA PREVENT comparison on the test set (ages 30-79).
 9. SHAP explanations + figures.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config, plots
from .data import get_split, load_clean
from .evaluate import (bootstrap_auc_ci, classification_metrics,
                       paired_bootstrap_auc_diff, youden_threshold)
from .models import DEFAULT_TRIALS, DISPLAY_NAMES, TREE_MODELS, build, suggest_params
from .prevent import prevent_risk_arrays

ENSEMBLE_MARGIN = 0.002
FEATURE_SET_LABELS = {"full": "Full", "no_labs": "No labs", "no_bp": "No BP", "profile_only": "Profile only"}

# Assumptions needed to run PREVENT on the cardio dataset, which has no HDL,
# eGFR, numeric cholesterol or medication data. Reported in the paper.
PREVENT_ASSUMPTIONS = {
    "total_c_mgdl_by_category": {1: 180.0, 2: 220.0, 3: 260.0},
    "hdl_c_mgdl": {"female": 55.0, "male": 45.0},
    "egfr": 90.0,
    "diabetes": "glucose category == 3 (well above normal)",
    "bp_treated": 0,
    "statin": 0,
    "outcome": "10-year total CVD",
}


def log(msg: str):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def cv_folds(y) -> list:
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    return list(skf.split(np.zeros(len(y)), y))


def oof_predict(name, params, X, y, folds) -> tuple[np.ndarray, list[float]]:
    oof = np.zeros(len(y))
    fold_aucs = []
    for tr, va in folds:
        m = build(name, params, list(X.columns)).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold_aucs.append(roc_auc_score(y[va], oof[va]))
    return oof, fold_aucs


def tune(name, X, y, folds, n_trials) -> tuple[dict, list]:
    def objective(trial):
        params = suggest_params(name, trial)
        aucs = []
        for k, (tr, va) in enumerate(folds):
            m = build(name, params, list(X.columns)).fit(X.iloc[tr], y[tr])
            aucs.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
            trial.report(float(np.mean(aucs)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    history = [{"trial": t.number, "value": t.value, "state": t.state.name, **t.params}
               for t in study.trials]
    return study.best_trial.params, history


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_TRIALS))
    ap.add_argument("--trial-scale", type=float, default=1.0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for d in (config.RESULTS_DIR, config.FIGURES_DIR, config.MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. data -----------------------------------------------------------------
    df, cleaning_log = load_clean()
    split = get_split(df)
    dev, test = df[split == "dev"].reset_index(drop=True), df[split == "test"].reset_index(drop=True)
    y_dev, y_test = dev[config.TARGET].to_numpy(), test[config.TARGET].to_numpy()
    feats = config.FEATURE_SETS["full"]
    X_dev, X_test = dev[feats], test[feats]
    folds = cv_folds(y_dev)
    log(f"data: {len(df)} clean records | dev {len(dev)} | test {len(test)} | CVD rate {df[config.TARGET].mean():.3f}")

    # 2-4. tune, OOF, test --------------------------------------------------------
    best_params, oof, cv_aucs, test_pred, fitted, histories = {}, {}, {}, {}, {}, {}
    for name in args.models:
        n_trials = max(2, round(DEFAULT_TRIALS[name] * args.trial_scale))
        t = time.time()
        best_params[name], histories[name] = tune(name, X_dev, y_dev, folds, n_trials)
        oof[name], cv_aucs[name] = oof_predict(name, best_params[name], X_dev, y_dev, folds)
        fitted[name] = build(name, best_params[name], feats).fit(X_dev, y_dev)
        test_pred[name] = fitted[name].predict_proba(X_test)[:, 1]
        log(f"{name:14s} trials={n_trials:3d} CV AUC {np.mean(cv_aucs[name]):.4f} ± {np.std(cv_aucs[name]):.4f} "
            f"| test AUC {roc_auc_score(y_test, test_pred[name]):.4f} | {time.time() - t:.0f}s")

    singles = sorted(args.models, key=lambda k: -np.mean(cv_aucs[k]))
    if len(singles) >= 3:
        top3 = singles[:3]
        oof["ensemble"] = np.mean([oof[k] for k in top3], axis=0)
        cv_aucs["ensemble"] = [roc_auc_score(y_dev[va], oof["ensemble"][va]) for _, va in folds]
        test_pred["ensemble"] = np.mean([test_pred[k] for k in top3], axis=0)
        log(f"ensemble({'+'.join(top3)}) CV AUC {np.mean(cv_aucs['ensemble']):.4f}")
    else:
        top3 = []

    # cost of the monotonic constraints: best GBM refit without them
    gbms = [k for k in singles if k in ("xgboost", "lightgbm", "catboost")]
    if gbms:
        g = gbms[0]
        oof_u = np.zeros(len(y_dev)); cv_u = []
        for tr, va in folds:
            m = build(g, best_params[g], feats, monotone=False).fit(X_dev.iloc[tr], y_dev[tr])
            oof_u[va] = m.predict_proba(X_dev.iloc[va])[:, 1]
            cv_u.append(roc_auc_score(y_dev[va], oof_u[va]))
        cv_aucs["unconstrained"] = cv_u
        test_pred["unconstrained"] = build(g, best_params[g], feats, monotone=False).fit(
            X_dev, y_dev).predict_proba(X_test)[:, 1]
        log(f"unconstrained {g}: CV AUC {np.mean(cv_u):.4f} | test AUC {roc_auc_score(y_test, test_pred['unconstrained']):.4f}")

    comparison = []
    for key in test_pred:
        m = classification_metrics(y_test, test_pred[key])
        lo, hi = bootstrap_auc_ci(y_test, test_pred[key], n=args.bootstrap)
        label = DISPLAY_NAMES[key] if key != "unconstrained" else f"{DISPLAY_NAMES[gbms[0]]} (no constraints)"
        comparison.append({"model": key, "display_name": label,
                           "cv_auc_mean": float(np.mean(cv_aucs[key])), "cv_auc_std": float(np.std(cv_aucs[key])),
                           "test_auc_ci_low": lo, "test_auc_ci_high": hi,
                           **{f"test_{k}": v for k, v in m.items()}})
    comparison = sorted(comparison, key=lambda r: -r["cv_auc_mean"])
    pd.DataFrame(comparison).to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    (config.RESULTS_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2, default=str))
    (config.RESULTS_DIR / "optuna_history.json").write_text(json.dumps(histories, indent=1, default=str))

    # 5. choose the shipped model ---------------------------------------------------
    ship = singles[0]
    if top3 and np.mean(cv_aucs["ensemble"]) - np.mean(cv_aucs[ship]) >= ENSEMBLE_MARGIN:
        log(f"NOTE: ensemble beats {ship} by >= {ENSEMBLE_MARGIN} CV AUC - consider shipping it")
    log(f"shipping: {ship}")

    # 6. calibration ---------------------------------------------------------------
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof[ship], y_dev)
    p_test_raw = test_pred[ship]
    p_test_cal = calibrator.predict(p_test_raw)
    youden = youden_threshold(y_dev, calibrator.predict(oof[ship]))
    shipped_metrics = {
        "raw@0.5": classification_metrics(y_test, p_test_raw),
        "calibrated@0.5": classification_metrics(y_test, p_test_cal),
        "calibrated@youden_dev": classification_metrics(y_test, p_test_cal, threshold=youden),
    }
    shipped_metrics["calibrated@0.5"]["auc_ci"] = bootstrap_auc_ci(y_test, p_test_cal, n=args.bootstrap)

    # risk-category bands: observed CVD rate per band on the test set
    cats = pd.Series([config.risk_category(p) for p in p_test_cal])
    band_rows = []
    lower = 0.0
    for upper, cname in config.CATEGORY_BANDS:
        m = (cats == cname).to_numpy()
        band_rows.append({"category": cname, "prob_range": f"[{lower:.2f}, {min(upper, 1):.2f})",
                          "n": int(m.sum()), "share": float(m.mean()),
                          "observed_cvd_rate": float(y_test[m].mean()) if m.any() else float("nan")})
        lower = upper
    pd.DataFrame(band_rows).to_csv(config.RESULTS_DIR / "risk_categories_test.csv", index=False)

    # 7. feature-set ablation + per-feature-set artefacts ---------------------------------
    ablation_rows = []
    for fs, cols in config.FEATURE_SETS.items():
        if fs == "full":
            oof_fs, aucs_fs, model_fs, p_fs = oof[ship], cv_aucs[ship], fitted[ship], p_test_raw
        else:
            oof_fs, aucs_fs = oof_predict(ship, best_params[ship], dev[cols], y_dev, folds)
            model_fs = build(ship, best_params[ship], cols).fit(dev[cols], y_dev)
            p_fs = model_fs.predict_proba(test[cols])[:, 1]
        cal_fs = calibrator if fs == "full" else IsotonicRegression(
            out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof_fs, y_dev)
        p_fs_cal = cal_fs.predict(p_fs)
        m = classification_metrics(y_test, p_fs_cal)
        lo, hi = bootstrap_auc_ci(y_test, p_fs, n=args.bootstrap)
        ablation_rows.append({"feature_set": fs, "label": FEATURE_SET_LABELS[fs], "n_features": len(cols),
                              "features": " ".join(cols), "cv_mean": float(np.mean(aucs_fs)),
                              "cv_std": float(np.std(aucs_fs)), "test_auc": roc_auc_score(y_test, p_fs),
                              "test_auc_ci_low": lo, "test_auc_ci_high": hi,
                              "test_accuracy": m["accuracy"], "test_f1": m["f1"], "test_brier": m["brier"]})
        joblib.dump({
            "model": model_fs, "calibrator": cal_fs, "model_name": ship, "feature_set": fs,
            "features": cols, "feature_labels": {c: config.FEATURE_LABELS[c] for c in cols},
            "params": best_params[ship], "category_bands": config.CATEGORY_BANDS,
            "test_metrics": m, "trained_at": datetime.now(timezone.utc).isoformat(),
        }, config.MODELS_DIR / f"risk_model_{fs}.joblib")
        log(f"feature set {fs:13s} CV AUC {np.mean(aucs_fs):.4f} | test AUC {roc_auc_score(y_test, p_fs):.4f}")
    pd.DataFrame(ablation_rows).to_csv(config.RESULTS_DIR / "feature_set_ablation.csv", index=False)

    # 8. PREVENT comparison -----------------------------------------------------------
    a = PREVENT_ASSUMPTIONS
    mask = test["age_years"].between(30, 79).to_numpy()
    tt = test[mask]
    female = tt["sex_male"].to_numpy() == 0
    p_prevent = prevent_risk_arrays(
        age=tt["age_years"], female=female,
        total_c=tt["cholesterol_cat"].map(a["total_c_mgdl_by_category"]),
        hdl_c=np.where(female, a["hdl_c_mgdl"]["female"], a["hdl_c_mgdl"]["male"]),
        sbp=tt["sbp"], diabetes=(tt["glucose_cat"] == 3).astype(int), smoking=tt["smoker"],
        egfr=a["egfr"], bmi=tt["bmi"], bp_treated=a["bp_treated"], statin=a["statin"])
    y_sub = y_test[mask]
    prevent_result = {
        "n_test_ages_30_79": int(mask.sum()),
        "assumptions": {k: (str(v) if not isinstance(v, (int, float, str)) else v) for k, v in a.items()},
        "prevent_auc": roc_auc_score(y_sub, p_prevent),
        "prevent_auc_ci": bootstrap_auc_ci(y_sub, p_prevent, n=args.bootstrap),
        "model_auc": roc_auc_score(y_sub, p_test_cal[mask]),
        "model_auc_ci": bootstrap_auc_ci(y_sub, p_test_cal[mask], n=args.bootstrap),
        "model_minus_prevent": paired_bootstrap_auc_diff(y_sub, p_test_raw[mask], p_prevent, n=args.bootstrap),
        "note": "PREVENT predicts 10-year incident CVD; the cardio label is CVD present at examination, "
                "so only discrimination (AUC) is compared - calibration is not comparable.",
    }
    (config.RESULTS_DIR / "prevent_comparison.json").write_text(json.dumps(prevent_result, indent=2))
    log(f"PREVENT AUC {prevent_result['prevent_auc']:.4f} vs model {prevent_result['model_auc']:.4f}")

    # 9. SHAP + figures ---------------------------------------------------------------
    import warnings
    import shap
    warnings.filterwarnings("ignore", message=".*TreeExplainer shap values output has changed.*")
    sample = X_test.sample(n=min(2000, len(X_test)), random_state=config.SEED)
    if ship in TREE_MODELS:
        explainer = shap.TreeExplainer(fitted[ship])
        sv = explainer.shap_values(sample)
        sv = sv[1] if isinstance(sv, list) else sv
        if sv.ndim == 3:
            sv = sv[:, :, 1]
    else:
        background = shap.sample(X_dev, 200, random_state=config.SEED)
        explainer = shap.Explainer(lambda d: fitted[ship].predict_proba(pd.DataFrame(d, columns=feats))[:, 1], background)
        sv = explainer(sample).values
    importance = (pd.DataFrame({"feature": feats, "label": [config.FEATURE_LABELS[f] for f in feats],
                                "mean_abs_shap": np.abs(sv).mean(axis=0)})
                  .sort_values("mean_abs_shap", ascending=False))
    importance.to_csv(config.RESULTS_DIR / "shap_importance.csv", index=False)

    plots.setup()
    names = {r["model"]: r["display_name"] for r in comparison}
    plots.roc_models(y_test, {k: v for k, v in test_pred.items() if k != "unconstrained"}, names, config.FIGURES_DIR)
    plots.auc_forest([{"key": r["model"], "label": r["display_name"], "auc": r["test_roc_auc"],
                       "lo": r["test_auc_ci_low"], "hi": r["test_auc_ci_high"]}
                      for r in sorted(comparison, key=lambda r: -r["test_roc_auc"])], config.FIGURES_DIR)
    color = plots.STYLE[ship][0]
    plots.calibration(y_test, {f"{DISPLAY_NAMES[ship]} (raw)": (p_test_raw, plots.INK_2, "--"),
                               f"{DISPLAY_NAMES[ship]} (isotonic)": (p_test_cal, color, "-")},
                      config.FIGURES_DIR)
    plots.ablation(ablation_rows, config.FIGURES_DIR)
    plots.roc_vs_prevent(y_sub, p_test_cal[mask], p_prevent, ship, f"HeartSense ({DISPLAY_NAMES[ship]})",
                         config.FIGURES_DIR)
    plots.shap_summary(sv, sample, config.FEATURE_LABELS, config.FIGURES_DIR)

    # summary -------------------------------------------------------------------------
    import catboost, lightgbm, sklearn, xgboost
    summary = {
        "run_finished": datetime.now(timezone.utc).isoformat(),
        "runtime_minutes": round((time.time() - t0) / 60, 1),
        "seed": config.SEED, "cv_folds": config.CV_FOLDS, "test_size": config.TEST_SIZE,
        "dataset": {"name": "Kaggle Cardiovascular Disease dataset (sulianova)", "raw_records": 70000,
                    "clean_records": len(df), "dev": len(dev), "test": len(test),
                    "cvd_rate": float(df[config.TARGET].mean()), "cleaning": cleaning_log},
        "models_compared": args.models, "monotone_constraints": config.MONOTONE, "ensemble_members": top3,
        "shipped_model": ship, "shipped_params": best_params[ship],
        "shipped_test_metrics": shipped_metrics, "youden_threshold_dev": youden,
        "risk_category_bands": band_rows, "prevent": prevent_result,
        "top_features_shap": importance.head(5)[["label", "mean_abs_shap"]].to_dict("records"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                     "catboost": catboost.__version__, "shap": shap.__version__},
    }
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"done in {summary['runtime_minutes']} min")


if __name__ == "__main__":
    main()
