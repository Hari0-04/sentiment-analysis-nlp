"""
train.py
--------
Trains and evaluates three classification models on TF-IDF features:
    1. Logistic Regression
    2. Random Forest
    3. Support Vector Machine (linear kernel, probability=True)

Selects the best model based on weighted F1 score and macro ROC-AUC,
then persists the winning model + fitted TF-IDF vectorizer + label
encoder to models/ using joblib.

Run:
    python src/train.py
"""

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import build_tfidf_vectorizer, preprocess_for_vectorizer

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PLOT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def load_and_prepare(csv_path="data/product_reviews.csv"):
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} reviews.")
    print("Preprocessing text (tokenize, remove stopwords, stem)...")
    df["clean_review"] = df["review"].apply(preprocess_for_vectorizer)
    return df


def train_all_models(df):
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["sentiment"])

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_review"], y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = build_tfidf_vectorizer(max_features=5000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
        ),
        "SVM (Linear Kernel)": SVC(kernel="linear", C=1.0, probability=True, random_state=42),
    }

    results = {}
    fitted_models = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

        f1 = f1_score(y_test, y_pred, average="weighted")
        roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")

        results[name] = {
            "f1_weighted": round(float(f1), 4),
            "roc_auc_macro": round(float(roc_auc), 4),
            "train_time_sec": round(elapsed, 2),
        }
        fitted_models[name] = model

        print(f"  F1 (weighted): {f1:.4f} | ROC-AUC (macro): {roc_auc:.4f} | Time: {elapsed:.2f}s")
        print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

        # Confusion matrix plot
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=label_encoder.classes_,
            cmap="Blues", ax=ax, colorbar=False
        )
        ax.set_title(f"Confusion Matrix: {name}")
        plt.tight_layout()
        fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(os.path.join(PLOT_DIR, f"confusion_matrix_{fname}.png"), dpi=150)
        plt.close()

    return results, fitted_models, vectorizer, label_encoder, (X_test_text, y_test)


def plot_model_comparison(results):
    names = list(results.keys())
    f1_scores = [results[n]["f1_weighted"] for n in names]
    auc_scores = [results[n]["roc_auc_macro"] for n in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, f1_scores, width, label="F1 (weighted)", color="#4C72B0")
    ax.bar(x + width / 2, auc_scores, width, label="ROC-AUC (macro)", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: F1 vs ROC-AUC")
    ax.legend()
    for i, v in enumerate(f1_scores):
        ax.text(i - width / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    for i, v in enumerate(auc_scores):
        ax.text(i + width / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "model_comparison.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved:", out)


def select_best_model(results):
    # Rank by average of F1(weighted) and ROC-AUC(macro)
    best_name, best_score = None, -1
    for name, metrics in results.items():
        combined = (metrics["f1_weighted"] + metrics["roc_auc_macro"]) / 2
        if combined > best_score:
            best_score = combined
            best_name = name
    return best_name


def main():
    df = load_and_prepare()
    results, fitted_models, vectorizer, label_encoder, _ = train_all_models(df)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    for name, m in results.items():
        print(f"{name:25s} | F1: {m['f1_weighted']:.4f} | ROC-AUC: {m['roc_auc_macro']:.4f} | Time: {m['train_time_sec']}s")

    plot_model_comparison(results)

    best_name = select_best_model(results)
    print(f"\nBest model selected: {best_name}")

    best_model = fitted_models[best_name]

    # Persist artifacts
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    with open(os.path.join(MODEL_DIR, "model_info.txt"), "w") as f:
        f.write(f"Best Model: {best_name}\n")
        f.write(f"F1 (weighted): {results[best_name]['f1_weighted']}\n")
        f.write(f"ROC-AUC (macro): {results[best_name]['roc_auc_macro']}\n")

    print(f"\nSaved best model -> models/best_model.pkl")
    print(f"Saved vectorizer  -> models/tfidf_vectorizer.pkl")
    print(f"Saved metrics     -> models/metrics.json")


if __name__ == "__main__":
    main()
