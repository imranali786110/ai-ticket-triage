"""
train.py

Trains and compares two classifiers on TF-IDF features:
  1. Logistic Regression — fast, interpretable, strong text baseline
  2. MLPClassifier — a small neural network, to test whether a
     non-linear model captures patterns the linear baseline misses

Reports accuracy, macro-F1, and a full classification report for both,
then saves the better-performing model.

Usage:
    python src/train.py
"""

import os
import sys

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

sys.path.append(os.path.dirname(__file__))
from features import build_tfidf_features  # noqa: E402
from preprocess import clean_dataset  # noqa: E402


def train_and_compare(df):
    X, vectorizer = build_tfidf_features(df["clean_text"])
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}

    # --- Model 1: Logistic Regression ---
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
    logreg.fit(X_train, y_train)
    preds_lr = logreg.predict(X_test)
    results["logistic_regression"] = {
        "model": logreg,
        "accuracy": accuracy_score(y_test, preds_lr),
        "macro_f1": f1_score(y_test, preds_lr, average="macro"),
        "preds": preds_lr,
    }

    # --- Model 2: Neural network (MLP) ---
    # Note: sklearn's early_stopping validation path has a bug with
    # string class labels in some versions, so we disable it and use
    # a fixed iteration budget instead.
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        max_iter=300,
        random_state=42,
        early_stopping=False,
    )
    mlp.fit(X_train, y_train)
    preds_mlp = mlp.predict(X_test)
    results["neural_network"] = {
        "model": mlp,
        "accuracy": accuracy_score(y_test, preds_mlp),
        "macro_f1": f1_score(y_test, preds_mlp, average="macro"),
        "preds": preds_mlp,
    }

    print("=" * 60)
    for name, r in results.items():
        print(f"{name:22s}  accuracy={r['accuracy']:.1%}   macro-F1={r['macro_f1']:.1%}")
    print("=" * 60)

    best_name = max(results, key=lambda k: results[k]["macro_f1"])
    print(f"\nBest model: {best_name}")
    print(classification_report(y_test, results[best_name]["preds"]))

    return {
        "vectorizer": vectorizer,
        "results": results,
        "best_name": best_name,
        "X_test": X_test,
        "y_test": y_test,
        "y_train": y_train,
    }


def run(data_path: str = None):
    from data_loader import LOCAL_PATH, load_raw

    path = data_path or LOCAL_PATH
    raw = load_raw(path)
    df = clean_dataset(raw)
    print(f"{len(df)} tickets across {df['category'].nunique()} categories")

    outcome = train_and_compare(df)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(out_dir, exist_ok=True)
    best = outcome["results"][outcome["best_name"]]["model"]
    joblib.dump(best, os.path.join(out_dir, "ticket_classifier.pkl"))
    joblib.dump(outcome["vectorizer"], os.path.join(out_dir, "vectorizer.pkl"))
    print(f"Best model ({outcome['best_name']}) saved to {out_dir}/")

    return outcome, df


if __name__ == "__main__":
    run()
