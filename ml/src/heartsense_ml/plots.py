"""Publication figures (IEEE column widths, PNG 300 dpi + vector PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

SINGLE_COL = 3.5   # inches, IEEE single column
DOUBLE_COL = 7.16  # inches, IEEE double column

INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d4"

# Colour follows the entity (never its rank); line style is the secondary
# encoding so the figures still read in grayscale print.
STYLE = {
    "logreg":        ("#2a78d6", "-"),
    "random_forest": ("#eb6834", "--"),
    "xgboost":       ("#1baf7a", "-."),
    "lightgbm":      ("#eda100", ":"),
    "catboost":      ("#e87ba4", (0, (5, 1))),
    "mlp":           ("#008300", (0, (3, 1, 1, 1, 1, 1))),
    "ensemble":      ("#6250d6", (0, (1, 1))),
    "prevent":       ("#e34948", "--"),
}


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
        "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.4, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png")
    fig.savefig(out_dir / f"{name}.pdf")
    plt.close(fig)


def roc_models(y, preds: dict, names: dict, out_dir: Path, name="fig_roc_models"):
    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.92))
    ax.plot([0, 1], [0, 1], color=GRID, lw=0.8, ls="-", zorder=0)
    order = sorted(preds, key=lambda k: -roc_auc_score(y, preds[k]))
    for key in order:
        fpr, tpr, _ = roc_curve(y, preds[key])
        color, ls = STYLE.get(key, (INK_2, "-"))
        ax.plot(fpr, tpr, color=color, ls=ls, label=f"{names[key]} ({roc_auc_score(y, preds[key]):.3f})")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right", title="Model (test AUC)", title_fontsize=6.5)
    save(fig, out_dir, name)


def auc_forest(rows: list[dict], out_dir: Path, name="fig_auc_forest"):
    """rows: [{key, label, auc, lo, hi, cv_mean, cv_std}] sorted best-first."""
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 0.28 * len(rows) + 0.6))
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        color = STYLE.get(r["key"], (INK_2, "-"))[0]
        ax.plot([r["lo"], r["hi"]], [y, y], color=color, lw=1.6, solid_capstyle="round")
        ax.plot(r["auc"], y, "o", ms=5, color=color, mec="white", mew=0.8)
        ax.text(r["hi"] + 0.0015, y, f"{r['auc']:.3f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.set_xlabel("Test ROC-AUC (95% bootstrap CI)")
    ax.grid(axis="y", visible=False)
    lo = min(r["lo"] for r in rows); hi = max(r["hi"] for r in rows)
    ax.set_xlim(lo - 0.005, hi + 0.012)
    save(fig, out_dir, name)


def calibration(y, curves: dict, out_dir: Path, name="fig_calibration"):
    """curves: {label: (probabilities, colour, linestyle)}"""
    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.92))
    ax.plot([0, 1], [0, 1], color=GRID, lw=0.8, zorder=0, label="Perfect calibration")
    for label, (p, color, ls) in curves.items():
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, color=color, ls=ls, marker="o", ms=3.5, mec="white", mew=0.6, label=label)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed CVD fraction")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    save(fig, out_dir, name)


def ablation(rows: list[dict], out_dir: Path, name="fig_feature_sets"):
    """Dot plot (no truncated bars): test AUC with 95% CI, plus CV mean.
    rows: [{label, cv_mean, test_auc, test_auc_ci_low, test_auc_ci_high}]."""
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 0.36 * len(rows) + 0.7))
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        ax.plot([r["test_auc_ci_low"], r["test_auc_ci_high"]], [y, y], color="#2a78d6", lw=1.6,
                solid_capstyle="round")
        ax.plot(r["test_auc"], y, "o", ms=5.5, color="#2a78d6", mec="white", mew=0.8)
        ax.plot(r["cv_mean"], y, "D", ms=3.5, mfc="white", mec=INK, mew=0.8)
        ax.text(r["test_auc_ci_high"] + 0.004, y, f"{r['test_auc']:.3f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.set_xlabel("ROC-AUC")
    ax.grid(axis="y", visible=False)
    lo = min(r["test_auc_ci_low"] for r in rows); hi = max(r["test_auc_ci_high"] for r in rows)
    ax.set_xlim(lo - 0.01, hi + 0.025)
    ax.plot([], [], "o", color="#2a78d6", ms=5, label="Test AUC (95% CI)")
    ax.plot([], [], "D", mfc="white", mec=INK, ms=3.5, label="5-fold CV mean")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.3, borderaxespad=0.2)
    save(fig, out_dir, name)


def roc_vs_prevent(y, p_model, p_prevent, model_key, model_label, out_dir: Path, name="fig_roc_vs_prevent"):
    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.92))
    ax.plot([0, 1], [0, 1], color=GRID, lw=0.8, zorder=0)
    for key, p, label in ((model_key, p_model, model_label), ("prevent", p_prevent, "AHA PREVENT (10-yr total CVD)")):
        fpr, tpr, _ = roc_curve(y, p)
        color, ls = STYLE[key]
        ax.plot(fpr, tpr, color=color, ls="-" if key == model_key else ls,
                label=f"{label} ({roc_auc_score(y, p):.3f})")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="lower right", title="Test AUC, ages 30-79", title_fontsize=6.5)
    save(fig, out_dir, name)


def shap_summary(shap_values, X, labels: dict, out_dir: Path, name="fig_shap_summary"):
    import shap
    setup()
    shap.summary_plot(shap_values, X.rename(columns=labels), show=False, max_display=12,
                      plot_size=(SINGLE_COL + 0.6, 3.0), color_bar_label="Feature value")
    fig = plt.gcf()
    for ax in fig.axes:
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(7.5)
        ax.yaxis.label.set_size(7.5)  # colour-bar label
    fig.axes[0].set_xlabel("SHAP value (impact on log-odds of CVD)")
    save(fig, out_dir, name)
