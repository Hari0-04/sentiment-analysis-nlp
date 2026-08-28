# 💬 Sentiment Analysis — NLP Classification

An end-to-end NLP pipeline that classifies product reviews as **positive**, **negative**, or **neutral**, with a live Streamlit demo for real-time predictions.

**Stack:** Python · NLTK · TF-IDF · Scikit-learn · Pandas · Matplotlib · Seaborn · Streamlit

---

## ✨ Highlights

- **End-to-end NLP pipeline**: tokenization → stopword removal → stemming → TF-IDF vectorization on a product review dataset.
- **3 models trained & compared**: Logistic Regression, Random Forest, and SVM — evaluated on weighted F1 and macro ROC-AUC, with the best one auto-selected and persisted.
- **EDA**: word frequency distributions, sentiment class balance, and review length patterns visualized with Matplotlib/Seaborn.
- **Interactive Streamlit app**: type any text and get a real-time sentiment prediction with per-class confidence scores.

---

## 📁 Project Structure

```
sentiment-analysis-nlp/
├── app.py                        # Streamlit app (interactive predictions)
├── requirements.txt
├── data/
│   └── product_reviews.csv       # Review dataset (generated)
├── src/
│   ├── generate_dataset.py       # Builds the review dataset
│   ├── preprocessing.py          # Cleaning, tokenization, stemming, TF-IDF
│   ├── eda.py                    # Exploratory data analysis + plots
│   └── train.py                  # Trains & compares 3 models, saves the best
├── models/                       # Saved model, vectorizer, label encoder, metrics
├── outputs/plots/                # Generated EDA & evaluation charts
└── .streamlit/config.toml        # App theme
```

---

## 🚀 Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Re)generate the dataset [optional — a dataset is already included]
python src/generate_dataset.py

# 4. Run EDA (saves charts to outputs/plots/)
python src/eda.py

# 5. Train & compare models (saves best model to models/)
python src/train.py

# 6. Launch the Streamlit app
streamlit run app.py
```

The app will open at `http://localhost:8501`. Trained model artifacts are already included in `models/`, so you can skip straight to step 6 for a quick demo.

---

## 🧠 Pipeline Details

### 1. Text Preprocessing (`src/preprocessing.py`)
- Lowercasing, URL/HTML/punctuation/digit stripping
- Tokenization via NLTK's `word_tokenize`
- Stopword removal (NLTK English stopword list)
- Stemming via Porter Stemmer
- TF-IDF vectorization (unigrams + bigrams, 5,000 max features)

### 2. Model Training (`src/train.py`)
Three classifiers are trained on identical TF-IDF features and compared:

| Model | F1 (weighted) | ROC-AUC (macro) |
|---|---|---|
| Logistic Regression | 0.968 | 0.972 |
| **Random Forest** ⭐ | **0.967** | **0.977** |
| SVM (Linear Kernel) | 0.968 | 0.975 |

*(Random Forest was auto-selected as the best model in this run based on combined F1 + ROC-AUC; results are saved to `models/metrics.json` and will vary slightly by run/seed.)*

### 3. EDA (`src/eda.py`)
Generates:
- Sentiment class balance chart
- Review length distribution (histogram + boxplot) by sentiment
- Top word frequencies, overall and per-sentiment class

All charts are saved to `outputs/plots/`.

### 4. Streamlit App (`app.py`)
Loads the persisted best model + TF-IDF vectorizer, accepts free-text input, and returns the predicted sentiment with a confidence bar chart per class.

---

## 📊 Dataset Note

This project ships with a **synthetically generated** product-review dataset (`data/product_reviews.csv`, ~3,700 labeled reviews across 10 categories) built from varied phrase templates, with injected typos and ~5–8% ambiguous/noisy examples to mimic real-world review data. This keeps the project fully self-contained and reproducible without external downloads.

**To use a real dataset instead** (e.g. Amazon/Yelp reviews from Kaggle), just replace `data/product_reviews.csv` with your own file containing `review` and `sentiment` columns — the rest of the pipeline works unchanged.

---

## 🛠️ Tech Stack

- **NLP**: NLTK (tokenization, stopwords, stemming)
- **Feature Engineering**: Scikit-learn `TfidfVectorizer`
- **Modeling**: Scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `SVC`)
- **Evaluation**: F1 score, ROC-AUC, confusion matrices
- **Visualization**: Matplotlib, Seaborn
- **Deployment**: Streamlit

---

## 📄 License

MIT — feel free to fork and adapt for your own projects.
