"""Runs the documented commands end to end on artificial data."""

import os
import subprocess
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run(
        [sys.executable, str(ROOT / script), *args], cwd=cwd, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_raw_csv_to_final_pipeline(payloads, tmp_path):
    payloads.to_csv(tmp_path / "SQLiV3.csv", index=False)
    run("Projet_injection_sql/load_and_clean.py", cwd=tmp_path)
    run("Projet_injection_sql/preprocessing.py", cwd=tmp_path)
    run("train_and_tune.py", "--cv", "2", "--n_iter", "1", cwd=tmp_path)
    run("build_pipeline.py", cwd=tmp_path)

    pipeline = joblib.load(tmp_path / "data/processed/models/final_pipeline.joblib")
    assert pipeline.predict(["7' OR '7'='7' -- 12", "SELECT name FROM t3 WHERE id = 5"]).tolist() == [1, 0]
