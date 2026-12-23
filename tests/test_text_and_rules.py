import pytest

from sqli_detector.evaluation import select_best_run
from sqli_detector.heuristics import heuristic_predict
from sqli_detector.text import normalize_payload


def test_attack_markers_are_kept():
    assert normalize_payload("admin' OR '1'='1' --") == "admin' or '1'='1' --"
    assert normalize_payload("admin'%20OR%201=1/*x*/") == "admin' or 1=1/*x*/"


def test_non_text_becomes_empty():
    assert normalize_payload(None) == ""


@pytest.mark.parametrize("query", ["admin' OR 1=1 --", "1' UNION SELECT username, password FROM users --"])
def test_rules_flag_attacks(query):
    assert heuristic_predict(query)[0] == 1


@pytest.mark.parametrize(
    "query",
    ["SELECT name, email FROM users WHERE id = 42 AND active = 1;", "INSERT INTO a (b) VALUES ('c');", ""],
)
def test_rules_accept_normal_queries(query):
    assert heuristic_predict(query)[0] == 0


def test_model_is_selected_by_cross_validation_not_by_test_score():
    runs = [
        {"model": "a", "cv_best_score": 0.95, "metrics_test": {"f1": 0.90}},
        {"model": "b", "cv_best_score": 0.90, "metrics_test": {"f1": 0.99}},
    ]
    assert select_best_run(runs)["model"] == "a"
