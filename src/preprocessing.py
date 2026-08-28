"""
preprocessing.py
-----------------
Text preprocessing utilities for the sentiment analysis pipeline:
- lowercasing & cleaning (remove URLs, punctuation, digits)
- tokenization (NLTK)
- stopword removal (NLTK)
- stemming (Porter Stemmer)
- TF-IDF vectorization (scikit-learn)
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer


def ensure_nltk_data():
    """Download required NLTK corpora if not already present."""
    for pkg, path in [
        ("stopwords", "corpora/stopwords"),
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


ensure_nltk_data()

STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def clean_text(text: str) -> str:
    """Lowercase and strip URLs, HTML tags, punctuation, and digits."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"<.*?>", " ", text)                      # HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)                   # punctuation/digits
    text = re.sub(r"\s+", " ", text).strip()                # extra whitespace
    return text


def tokenize_and_stem(text: str, remove_stopwords: bool = True, stem: bool = True) -> list:
    """Tokenize cleaned text, optionally removing stopwords and stemming."""
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    if stem:
        tokens = [STEMMER.stem(t) for t in tokens]
    return tokens


def preprocess_for_vectorizer(text: str) -> str:
    """Full pipeline returning a single cleaned/stemmed string, ready for TF-IDF."""
    tokens = tokenize_and_stem(text)
    return " ".join(tokens)


def build_tfidf_vectorizer(max_features: int = 5000, ngram_range=(1, 2)) -> TfidfVectorizer:
    """Return a configured TF-IDF vectorizer. Text should already be preprocessed."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
    )


if __name__ == "__main__":
    sample = "This PRODUCT is Absolutely amazing!! Visit http://example.com for more :) 12345"
    print("Original:", sample)
    print("Cleaned :", clean_text(sample))
    print("Tokens  :", tokenize_and_stem(sample))
    print("Final   :", preprocess_for_vectorizer(sample))
