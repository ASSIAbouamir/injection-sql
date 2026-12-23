"""Label parsing, deduplication, splitting and class balancing."""

import pandas as pd
from sklearn.model_selection import train_test_split

from sqli_detector.text import normalize_payload

POSITIVE = {"1", "true", "attack", "sqli", "malicious", "yes", "pos"}
NEGATIVE = {"0", "false", "benign", "normal", "no", "neg"}


def normalize_label(value: object) -> int | None:
    """Map a raw label to 0 (benign) or 1 (attack); None when it cannot be read."""
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in POSITIVE:
        return 1
    if text in NEGATIVE:
        return 0
    try:
        return int(float(text) != 0)
    except ValueError:
        return None


def deduplicate(df: pd.DataFrame, text_col: str = "Sentence", label_col: str = "Label") -> pd.DataFrame:
    """Keep one row per normalised payload.

    Payloads that appear with both labels are ambiguous and are removed.
    """
    key = df[text_col].map(normalize_payload)
    labels_per_key = df.groupby(key)[label_col].transform("nunique")
    keep = key.ne("") & labels_per_key.eq(1) & ~key.duplicated()
    return df[keep].reset_index(drop=True)


def split_then_balance(
    df: pd.DataFrame,
    test_size: float = 0.2,
    balance: str = "none",
    seed: int = 42,
    label_col: str = "Label",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split first, then resample the training part only.

    Resampling before the split would copy the same attack into both parts and
    inflate every test metric.
    """
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=df[label_col])
    if balance != "none":
        train = _resample(train, balance, seed, label_col)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _resample(df: pd.DataFrame, strategy: str, seed: int, label_col: str) -> pd.DataFrame:
    counts = df[label_col].value_counts()
    target = {"oversample": counts.max(), "undersample": counts.min()}[strategy]
    parts = [
        group.sample(target, replace=len(group) < target, random_state=seed)
        for _, group in df.groupby(label_col)
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed)
