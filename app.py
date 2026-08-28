"""
app.py
------
Streamlit application for the Sentiment Analysis project.

Loads the trained best model + TF-IDF vectorizer + label encoder and lets
users type in custom text to get a real-time sentiment prediction with
class confidence scores.

Run:
    streamlit run app.py
"""

import os
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from preprocessing import preprocess_for_vectorizer  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

st.set_page_config(
    page_title="Sentiment Analysis | NLP Classifier",
    page_icon="💬",
    layout="centered",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    return model, vectorizer, label_encoder


def get_model_info():
    info_path = os.path.join(MODEL_DIR, "model_info.txt")
    if os.path.exists(info_path):
        with open(info_path) as f:
            return f.read()
    return "Model info not available. Run `python src/train.py` first."


SENTIMENT_COLORS = {
    "positive": "#2E7D32",
    "negative": "#C62828",
    "neutral": "#616161",
}

SENTIMENT_EMOJI = {
    "positive": "😊",
    "negative": "😞",
    "neutral": "😐",
}


def main():
    st.title("💬 Sentiment Analysis")
    st.caption("NLP text classification pipeline — TF-IDF + Scikit-learn")

    try:
        model, vectorizer, label_encoder = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Model artifacts not found. Please run the training pipeline first:\n\n"
            "```\npython src/generate_dataset.py\npython src/train.py\n```"
        )
        st.stop()

    with st.sidebar:
        st.header("About")
        st.write(
            "This app classifies free-text product reviews into "
            "**positive**, **negative**, or **neutral** sentiment "
            "using a Scikit-learn model trained on TF-IDF features."
        )
        st.subheader("Pipeline")
        st.markdown(
            "- Tokenization (NLTK)\n"
            "- Stopword removal\n"
            "- Porter stemming\n"
            "- TF-IDF vectorization (1-2 grams)\n"
            "- Best of: Logistic Regression / Random Forest / SVM"
        )
        st.subheader("Current Model")
        st.code(get_model_info())

    st.subheader("Try it out")
    example_options = {
        "-- choose an example --": "",
        "Positive example": "Absolutely love this product! The quality is outstanding and shipping was super fast. Will definitely buy again!",
        "Negative example": "Very disappointed with this purchase. It broke after two days and customer service was no help at all.",
        "Neutral example": "It's an okay product. Does what it says but nothing special. Might consider other options next time.",
    }
    choice = st.selectbox("Load an example, or write your own below:", list(example_options.keys()))
    default_text = example_options[choice]

    user_text = st.text_area(
        "Enter review text:",
        value=default_text,
        height=140,
        placeholder="Type or paste a product review here...",
    )

    analyze = st.button("Analyze Sentiment", type="primary", use_container_width=True)

    if analyze:
        if not user_text.strip():
            st.warning("Please enter some text to analyze.")
        else:
            cleaned = preprocess_for_vectorizer(user_text)
            if not cleaned.strip():
                st.warning("Text became empty after preprocessing (only stopwords/punctuation). Try more descriptive text.")
            else:
                X = vectorizer.transform([cleaned])
                pred_idx = model.predict(X)[0]
                proba = model.predict_proba(X)[0]
                pred_label = label_encoder.inverse_transform([pred_idx])[0]

                emoji = SENTIMENT_EMOJI.get(pred_label, "")
                color = SENTIMENT_COLORS.get(pred_label, "#333")

                st.markdown("---")
                st.markdown(
                    f"### Prediction: <span style='color:{color}'>{pred_label.upper()} {emoji}</span>",
                    unsafe_allow_html=True,
                )

                conf_df = pd.DataFrame({
                    "sentiment": label_encoder.classes_,
                    "confidence": proba,
                }).sort_values("confidence", ascending=False)

                top_conf = conf_df.iloc[0]["confidence"]
                st.metric("Confidence", f"{top_conf * 100:.1f}%")

                fig, ax = plt.subplots(figsize=(6, 3))
                bar_colors = [SENTIMENT_COLORS.get(s, "#333") for s in conf_df["sentiment"]]
                ax.barh(conf_df["sentiment"], conf_df["confidence"], color=bar_colors)
                ax.set_xlim(0, 1)
                ax.set_xlabel("Confidence")
                ax.set_title("Class Probabilities")
                for i, v in enumerate(conf_df["confidence"]):
                    ax.text(v + 0.02, i, f"{v:.2f}", va="center")
                plt.tight_layout()
                st.pyplot(fig)

                with st.expander("See preprocessing details"):
                    st.write("**Original text:**")
                    st.write(user_text)
                    st.write("**After cleaning / stopword removal / stemming:**")
                    st.code(cleaned)

    st.markdown("---")
    st.caption(
        "Built with Python, NLTK, Scikit-learn, and Streamlit. "
        "See the project README for the full pipeline and EDA notebook/scripts."
    )


if __name__ == "__main__":
    main()
