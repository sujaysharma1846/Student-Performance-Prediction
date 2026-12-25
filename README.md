# Student Performance Prediction System

A Python and Machine Learning web application that estimates secondary-school Mathematics performance (**PASS**: `G3 >= 10` / **FAIL**: `G3 < 10`) using 30 demographic, family, academic, and lifestyle features — without prior period grades (`G1`, `G2`, `G3`) to prevent data leakage.

## Project Structure

```text
student-performance-prediction/
├── data/
│   ├── raw/                        # Unmodified UCI dataset (student-mat.csv)
│   └── processed/                  # Cleaned splits, preprocessor.joblib & metadata
├── models/                         # Saved sklearn Pipelines & best_model_metadata.json
├── notebooks/                      # Exploratory data analysis (EDA) notebooks
├── reports/
│   ├── figures/                    # EDA, confusion matrix, comparison & ROC charts
│   ├── model_evaluation.csv        # Tabular model evaluation metrics
│   ├── model_evaluation.json       # Detailed evaluation results & CV scores
│   └── model_evaluation_summary.md # Readable summary report
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py       # Reproducible preprocessing & EDA chart pipeline
│   ├── train.py                    # Train, compare, evaluate & save 3 classifiers
│   └── predict.py                  # Input validation, inference & study suggestions
├── tests/
│   └── __init__.py
├── app.py                          # Streamlit web application
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Streamlit Web App

Launch the application using the project virtual environment:

```bash
.venv/bin/streamlit run app.py
```

The app loads the pre-trained model pipeline from `models/best_model.joblib` (it does not retrain on startup).

## Reproducing the Data & Training Pipeline

If you ever want to regenerate processed artifacts, charts, or trained models:

```bash
# 1. Preprocess raw dataset & generate EDA figures
.venv/bin/python -m src.data_preprocessing

# 2. Train & compare classifiers (Logistic Regression, Random Forest, Decision Tree)
.venv/bin/python -m src.train
```

## Tech Stack

- **Python** 3.12
- **Pandas** & **NumPy** — Data manipulation and numerical computing
- **Scikit-learn** & **Joblib** — Preprocessing pipelines, classifiers, evaluation, and model serialization
- **Matplotlib** — EDA, evaluation, and probability visualizations
- **Streamlit** — Interactive web application and dashboard

## Limitations & Disclaimer

- Predictions exclude prior period grades (`G1`, `G2`, `G3`) to avoid data leakage, which makes early-term prediction inherently challenging (test accuracy `65.8%`, F1 `0.761`, Fail-class recall `34.6%`, ROC-AUC `0.589` for the selected Logistic Regression model).
- The dataset contains `395` Mathematics students from two Portuguese secondary schools, so results may not generalize to other institutions or subjects.
- **Predictions and study suggestions are educational estimates, not guarantees.**

## Dataset & Attribution

This project uses the original **Student Performance** dataset (`student-mat.csv`, Mathematics course, 395 rows × 33 columns, semicolon-delimited, target column `G3`) from the UCI Machine Learning Repository. The raw file is preserved unmodified in `data/raw/student-mat.csv`.

- **Source:** https://archive.ics.uci.edu/dataset/320/student+performance
- **Download Archive:** https://archive.ics.uci.edu/static/public/320/student+performance.zip
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) — Attribution is given to the original author and UCI Machine Learning Repository below.

### Citation

> Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T

Introductory paper:

> Cortez, P., & Silva, A. M. G. (2008). Using data mining to predict secondary school student performance. In A. Brito & J. Teixeira (Eds.), *Proceedings of the 5th Annual Future Business Technology Conference (FUBUTEC 2008)* (pp. 5–12). EUROSIS.
