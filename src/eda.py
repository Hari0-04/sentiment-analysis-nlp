"""
eda.py
------
Exploratory Data Analysis on the review dataset:
- sentiment class balance
- review length distribution (by word count)
- top word frequencies overall and per sentiment class

Saves all plots to outputs/plots/.
"""

import os
from collections import Counter

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import tokenize_and_stem

sns.set_theme(style="whitegrid")
PLOT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)


def plot_class_balance(df: pd.DataFrame):
    plt.figure(figsize=(6, 4.5))
    order = df["sentiment"].value_counts().index
    ax = sns.countplot(data=df, x="sentiment", order=order, hue="sentiment",
                        palette="viridis", legend=False)
    ax.set_title("Sentiment Class Balance")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    for container in ax.containers:
        ax.bar_label(container)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "class_balance.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved:", out)


def plot_review_length(df: pd.DataFrame):
    df = df.copy()
    df["word_count"] = df["review"].str.split().apply(len)

    plt.figure(figsize=(7, 4.5))
    sns.histplot(data=df, x="word_count", hue="sentiment", element="step",
                 stat="density", common_norm=False, palette="viridis")
    plt.title("Review Length Distribution by Sentiment")
    plt.xlabel("Word Count")
    plt.ylabel("Density")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "review_length_distribution.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved:", out)

    plt.figure(figsize=(6, 4.5))
    sns.boxplot(data=df, x="sentiment", y="word_count", hue="sentiment",
                palette="viridis", legend=False)
    plt.title("Review Length by Sentiment (Boxplot)")
    plt.xlabel("Sentiment")
    plt.ylabel("Word Count")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "review_length_boxplot.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved:", out)


def plot_top_words(df: pd.DataFrame, top_n: int = 20):
    all_tokens = []
    for text in df["review"]:
        all_tokens.extend(tokenize_and_stem(text))
    counts = Counter(all_tokens).most_common(top_n)
    words, freqs = zip(*counts)

    plt.figure(figsize=(8, 6))
    sns.barplot(x=list(freqs), y=list(words), hue=list(words), palette="mako", legend=False)
    plt.title(f"Top {top_n} Most Frequent Words (after cleaning/stemming)")
    plt.xlabel("Frequency")
    plt.ylabel("Word")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "top_words_overall.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved:", out)

    # Per-sentiment top words
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, sentiment in zip(axes, ["positive", "negative", "neutral"]):
        subset = df[df["sentiment"] == sentiment]["review"]
        tokens = []
        for text in subset:
            tokens.extend(tokenize_and_stem(text))
        counts = Counter(tokens).most_common(12)
        if counts:
            words, freqs = zip(*counts)
            sns.barplot(x=list(freqs), y=list(words), hue=list(words),
                        palette="mako", legend=False, ax=ax)
        ax.set_title(f"Top words: {sentiment}")
        ax.set_xlabel("Frequency")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "top_words_by_sentiment.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved:", out)


def run_eda(csv_path: str = "data/product_reviews.csv"):
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} reviews from {csv_path}")
    print(df["sentiment"].value_counts())
    plot_class_balance(df)
    plot_review_length(df)
    plot_top_words(df)
    print("\nEDA complete. Plots saved in outputs/plots/")


if __name__ == "__main__":
    run_eda()
