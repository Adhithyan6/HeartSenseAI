"""Load, clean and split the Kaggle cardiovascular dataset (70,000 records).

Cleaning removes physiologically implausible entries (a known issue with this
dataset: negative or swapped blood pressures, 50 cm heights, etc.). Every rule
and the number of rows it removes is logged so it can be reported in the paper.
"""
from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .features import from_raw_cardio

CLEANING_RULES = [
    ("duplicate records", None),
    ("height outside 120-220 cm", lambda d: d["height_cm"].between(120, 220)),
    ("weight outside 30-200 kg", lambda d: d["weight_kg"].between(30, 200)),
    ("systolic BP outside 80-250 mmHg", lambda d: d["sbp"].between(80, 250)),
    ("diastolic BP outside 40-160 mmHg", lambda d: d["dbp"].between(40, 160)),
    ("systolic <= diastolic", lambda d: d["sbp"] > d["dbp"]),
    ("BMI outside 13-60", lambda d: d["bmi"].between(13, 60)),
]


def load_clean(save: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    if not config.RAW_CSV.exists():
        raise FileNotFoundError(f"{config.RAW_CSV} missing - run scripts/download_data.sh")
    raw = pd.read_csv(config.RAW_CSV, sep=";")
    df = from_raw_cardio(raw)
    log = [{"step": "raw records", "removed": 0, "remaining": len(df)}]
    for name, keep in CLEANING_RULES:
        before = len(df)
        if keep is None:
            df = df.loc[~df.drop(columns="id").duplicated()]
        else:
            df = df.loc[keep(df)]
        log.append({"step": name, "removed": before - len(df), "remaining": len(df)})
    df = df.reset_index(drop=True)
    if save:
        config.PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.PROCESSED_CSV, index=False)
        (config.RESULTS_DIR / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    return df, log


def get_split(df: pd.DataFrame) -> pd.Series:
    """Stratified dev/test split. Saved to disk on first use so every later run
    (and the paper) uses exactly the same test records."""
    if config.SPLIT_CSV.exists():
        saved = pd.read_csv(config.SPLIT_CSV).set_index("id")["split"]
        if set(saved.index) == set(df["id"]):
            return df["id"].map(saved)
    dev_ids, test_ids = train_test_split(
        df["id"], test_size=config.TEST_SIZE, stratify=df[config.TARGET],
        random_state=config.SEED)
    split = pd.concat([pd.DataFrame({"id": dev_ids, "split": "dev"}),
                       pd.DataFrame({"id": test_ids, "split": "test"})]).sort_values("id")
    config.SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(config.SPLIT_CSV, index=False)
    return df["id"].map(split.set_index("id")["split"])
