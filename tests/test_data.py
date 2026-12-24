import pandas as pd
import pytest

from sqli_detector.data import deduplicate, normalize_label, split_then_balance


@pytest.mark.parametrize("balance", ["none", "oversample", "undersample"])
def test_test_payloads_never_appear_in_training(payloads, balance):
    train, test = split_then_balance(payloads, balance=balance)
    assert set(train["Sentence"]).isdisjoint(test["Sentence"])
    assert test["Sentence"].is_unique


def test_oversampling_balances_training_only(payloads):
    train, test = split_then_balance(payloads, balance="oversample")
    assert train["Label"].value_counts().nunique() == 1
    assert test["Label"].mean() == pytest.approx(payloads["Label"].mean())


def test_deduplicate_removes_copies_and_conflicts():
    df = pd.DataFrame(
        {
            "Sentence": ["SELECT 1", "select   1", "abc", "abc", "", "ok"],
            "Label": [0, 0, 0, 1, 0, 1],
        }
    )
    assert deduplicate(df)["Sentence"].tolist() == ["SELECT 1", "ok"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", 1), ("SQLi", 1), ("0.0", 0), ("benign", 0), ("???", None), (float("nan"), None)],
)
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected
