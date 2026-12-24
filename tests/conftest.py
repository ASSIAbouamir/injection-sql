import random

import pandas as pd
import pytest


@pytest.fixture
def payloads() -> pd.DataFrame:
    """Small artificial dataset. It checks the code, it does not measure the model."""
    rng = random.Random(0)
    benign = [f"select name from t{i} where id = {rng.randint(1, 10**6)}" for i in range(150)]
    attacks = [f"{i}' or '{i}'='{i}' -- {rng.randint(1, 10**6)}" for i in range(50)]
    return pd.DataFrame({"Sentence": benign + attacks, "Label": [0] * 150 + [1] * 50})
