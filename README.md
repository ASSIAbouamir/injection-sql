# SQL Injection Detection with Machine Learning

[![CI](https://github.com/ASSIAbouamir/injection-sql/actions/workflows/ci.yml/badge.svg)](https://github.com/ASSIAbouamir/injection-sql/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-orange)

A complete scikit-learn pipeline that classifies text payloads as **benign** or **SQL injection**, from raw CSV to an interactive demo. [Version française](README.fr.md)

- [Why this project](#why-this-project)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Evaluation protocol](#evaluation-protocol)
- [Limitations](#limitations)

## Why this project

SQL injection lets an attacker change a database query through user input. Fixed rules miss variants of known attacks. This project tests how far character patterns and classical models can go, with an evaluation designed to avoid overly optimistic scores.

**Features**

- Character n-gram TF-IDF (3 to 6 characters), which captures quotes, comments and operators
- Logistic Regression, Random Forest and XGBoost, tuned by random search or Optuna
- Soft voting and stacking ensembles
- One exported pipeline that accepts raw text
- Streamlit demo, with a rule-based fallback when no model has been trained

## How it works

```mermaid
flowchart LR
    A[SQLiV3.csv] --> B[Read labels<br/>remove duplicates]
    B --> C[Stratified split]
    C --> D[Training set]
    C --> E[Test set]
    D --> F[TF-IDF + model tuning<br/>5-fold cross-validation]
    F --> G[Best model by CV F1]
    G --> H[final_pipeline.joblib]
    E --> I[Final metrics]
    G --> I
    H --> J[Streamlit demo]
```

| Path | Role |
| --- | --- |
| `sqli_detector/` | Shared code: text normalisation, data splitting, metrics, demo rules |
| `Projet_injection_sql/load_and_clean.py` | Reads the raw CSV and writes `cleaned_data.csv` |
| `Projet_injection_sql/exploratory_analysis.py` | Lengths, entropy, n-grams, clustering |
| `Projet_injection_sql/preprocessing.py` | Train/test split and TF-IDF |
| `train_and_tune.py` | Random search and model selection |
| `optuna_tune.py`, `ensemble_models.py` | Optuna search, then voting and stacking |
| `build_pipeline.py` | Exports the final pipeline |
| `demo_app.py` | Streamlit demo |
| `tests/` | Unit tests and an end-to-end run on artificial data |

## Quick start

```bash
git clone https://github.com/ASSIAbouamir/injection-sql.git
cd injection-sql
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Try the demo right away, without training:

```bash
streamlit run demo_app.py
```

### Train the model

The dataset is **SQLiV3** by Syed Saqlain Hussain, published on Kaggle. It is not included here. Download it, place `SQLiV3.csv` in the project root, then run:

```bash
python Projet_injection_sql/load_and_clean.py
python Projet_injection_sql/preprocessing.py
python train_and_tune.py
python build_pipeline.py
```

Optional ensembles:

```bash
python optuna_tune.py --n_trials 60
python ensemble_models.py
```

### Use the exported pipeline

Run this from the project root, because the saved pipeline uses the `sqli_detector` package:

```python
import joblib

pipeline = joblib.load("data/processed/models/final_pipeline.joblib")
pipeline.predict(["admin' OR '1'='1' --"])   # 1 = attack, 0 = benign
```

Only load `.joblib` files that you created yourself: this format can execute code.

## Evaluation protocol

1. Rows without a readable label are removed, not counted as benign.
2. Duplicates are removed after normalisation, and payloads with contradictory labels are dropped.
3. Data is split 80/20 **before** any resampling, so no test payload is seen during training.
4. The model is chosen by cross-validation F1 on the training set. The test set is used only for the final report.
5. Precision, recall, F1, ROC AUC and the confusion matrix are saved in `data/processed/models/training_report.json`.

**Results:** no verified score is published yet. Earlier versions resampled the data before splitting it, which placed copies of the same attacks in both sets. Scores from those versions should not be used.

## Limitations

- Trained on one public dataset; behaviour on real traffic is unknown.
- Very similar payloads, differing by a number for example, can still fall on both sides of the split.
- An attacker can craft payloads to avoid the model.
- This is a study project. Parameterised queries remain the right protection against SQL injection.

## Development

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
```

## Roadmap

- [ ] Retrain on SQLiV3 and publish the verified metrics
- [ ] Test on a second dataset
- [ ] Group similar payloads before splitting
- [ ] Measure robustness to obfuscated attacks

## Author

**Assia Bouamir** · [GitHub](https://github.com/ASSIAbouamir) · [LinkedIn](https://www.linkedin.com/in/assiabouamir)

No license has been chosen yet, so all rights are reserved for now.
