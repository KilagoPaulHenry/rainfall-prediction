import argparse
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier


def evaluate(name, estimator, X_test, y_test, output):
    pred = estimator.predict(X_test)
    scores = {"model": name, "accuracy": accuracy_score(y_test, pred),
              "balanced_accuracy": balanced_accuracy_score(y_test, pred),
              "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0)}
    pd.DataFrame(classification_report(y_test, pred, output_dict=True,
                 zero_division=0)).T.to_csv(output / f"{name}_report.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, xticks_rotation=45)
    fig.tight_layout()
    fig.savefig(output / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return scores


def preprocessor(numeric, categorical, scale=False):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("numeric", Pipeline(steps), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical)
    ])


def validate_columns(df, columns):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, average_precision_score

NUMERIC = ["MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed", "WindSpeed9am",
           "Humidity9am", "Pressure9am", "Pressure3pm", "Temp9am", "Temp3pm"]
CATEGORICAL = ["WindGustDir", "WindDir9am", "RainToday"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "RainTomorrow"


def prepare(df):
    validate_columns(df, FEATURES)
    X = df[FEATURES].copy().replace("?", np.nan)
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    return X


def encode_target(series):
    labels = series.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    if labels.isna().any():
        raise ValueError("RainTomorrow must contain Yes/No or 0/1 labels")
    return labels.astype(int)


def run(data, output, unknown=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data)
    validate_columns(df, FEATURES + [TARGET])
    df = df.dropna(subset=[TARGET]).copy()
    X, y = prepare(df), encode_target(df[TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.3, random_state=0, stratify=y)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    candidates = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "decision_tree": DecisionTreeClassifier(criterion="entropy", random_state=0),
        "random_forest": RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0),
        "tuned_random_forest": RandomForestClassifier(random_state=0)
    }
    scores = []
    for name, model in candidates.items():
        pipe = Pipeline([("preprocess", preprocessor(NUMERIC, CATEGORICAL)), ("model", model)])
        if name == "tuned_random_forest":
            search = GridSearchCV(pipe, {"model__n_estimators": [12, 100],
                                        "model__max_depth": [5, 10],
                                        "model__min_samples_leaf": [1, 10],
                                        "model__class_weight": [None, "balanced"]},
                                  scoring="average_precision", cv=cv, n_jobs=1)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            (output / "best_parameters.json").write_text(json.dumps(search.best_params_, indent=2))
            best = pipe
        else:
            pipe.fit(X_train, y_train)
        scores.append(evaluate(name, pipe, X_test, y_test, output))
        pred, probability = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
        scores[-1].update(rain_precision=precision_score(y_test, pred, zero_division=0),
                          rain_recall=recall_score(y_test, pred, zero_division=0),
                          average_precision=average_precision_score(y_test, probability))
    joblib.dump(best, output / "rain_model.joblib")
    names = best.named_steps["preprocess"].get_feature_names_out()
    pd.DataFrame({"feature": names, "importance": best.named_steps["model"].feature_importances_}).sort_values(
        "importance", ascending=False).to_csv(output / "feature_importance.csv", index=False)
    if unknown:
        unseen = pd.read_csv(unknown)
        unseen_X = prepare(unseen)
        pred = pd.DataFrame({"RainTomorrow": best.predict(unseen_X),
                             "RainProbability": best.predict_proba(unseen_X)[:, 1]})
        if "row ID" in unseen.columns:
            pred.insert(0, "row ID", unseen["row ID"])
        pred.to_csv(output / "predictions.csv", index=False)
    results = pd.DataFrame(scores)
    results.to_csv(output / "metrics.csv", index=False)
    print(results.to_string(index=False))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train next-day rainfall classifiers")
    parser.add_argument("--data", default="data/Assignment3-TrainingData.csv")
    parser.add_argument("--unknown", default=None, help="Optional unlabeled CSV")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    run(args.data, args.output, args.unknown)
