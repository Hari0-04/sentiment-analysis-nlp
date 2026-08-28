"""
generate_dataset.py
--------------------
Generates a realistic, synthetic e-commerce product review dataset for
sentiment classification. Reviews are built from a large bank of
positive / negative / neutral phrase fragments across multiple product
categories, randomly combined and perturbed, so the resulting text has
natural variety in length, vocabulary, and structure.

This lets the whole pipeline (preprocessing -> TF-IDF -> model training ->
Streamlit app) run end-to-end without depending on an external dataset
download.

Run:
    python src/generate_dataset.py
Output:
    data/product_reviews.csv  (columns: review, sentiment, rating, category)
"""

import random
import pandas as pd

random.seed(42)

CATEGORIES = [
    "Electronics", "Home & Kitchen", "Clothing", "Beauty", "Sports & Outdoors",
    "Books", "Toys", "Automotive", "Grocery", "Office Supplies"
]

PRODUCT_NOUNS = [
    "product", "item", "purchase", "device", "gadget", "order", "package",
    "unit", "piece", "thing I bought"
]

POSITIVE_OPENERS = [
    "Absolutely love this {noun}!", "I'm so impressed with this {noun}.",
    "This {noun} exceeded my expectations.", "Best {noun} I've bought in years.",
    "Highly recommend this {noun} to anyone.", "What a fantastic {noun}!",
    "This {noun} is worth every penny.", "I'm extremely satisfied with this {noun}.",
    "Couldn't be happier with this {noun}.", "This {noun} is a total game changer.",
]

POSITIVE_DETAILS = [
    "The quality is outstanding and it works perfectly.",
    "Shipping was fast and the packaging was excellent.",
    "It's durable, well made, and looks even better in person.",
    "Customer service was friendly and resolved my question quickly.",
    "The price is very reasonable for the quality you get.",
    "It does exactly what it promises, no complaints at all.",
    "My whole family loves it and we use it every day.",
    "Setup was quick and easy, worked right out of the box.",
    "The design is sleek and the materials feel premium.",
    "It arrived earlier than expected and in perfect condition.",
    "This has made my daily routine so much easier.",
    "I've already recommended it to several friends.",
]

POSITIVE_CLOSERS = [
    "Will definitely buy again!", "Five stars, no hesitation.",
    "Would purchase again in a heartbeat.", "Can't recommend it enough.",
    "Already ordered a second one.", "This is going straight to my favorites list.",
]

NEGATIVE_OPENERS = [
    "Very disappointed with this {noun}.", "This {noun} did not meet my expectations.",
    "I regret buying this {noun}.", "Waste of money, avoid this {noun}.",
    "This {noun} broke after just a few uses.", "Not what I expected at all.",
    "I'm frustrated with this {noun}.", "This has to be the worst {noun} I've owned.",
    "Terrible experience with this {noun}.", "This {noun} was a huge letdown.",
]

NEGATIVE_DETAILS = [
    "The quality feels cheap and flimsy.",
    "It stopped working within a week of normal use.",
    "Customer service was unhelpful and slow to respond.",
    "The packaging was damaged and the item arrived scratched.",
    "It doesn't match the description or the pictures at all.",
    "Shipping took way longer than promised.",
    "The instructions were confusing and setup was a nightmare.",
    "It's overpriced for what you actually get.",
    "Several parts were missing from the box.",
    "It makes a strange noise and feels unsafe to use.",
    "I had to return it and the refund process was a hassle.",
    "The size runs completely different from what was listed.",
]

NEGATIVE_CLOSERS = [
    "Would not recommend to anyone.", "Definitely returning this.",
    "Save your money and look elsewhere.", "Extremely disappointed overall.",
    "Never buying from this brand again.", "One star is generous.",
]

NEUTRAL_OPENERS = [
    "This {noun} is okay, nothing special.", "It's an average {noun} overall.",
    "The {noun} is decent for the price.", "Mixed feelings about this {noun}.",
    "This {noun} does the job, but that's about it.", "A fairly standard {noun}.",
    "It's fine, met the basic expectations.", "This {noun} is neither great nor bad.",
]

NEUTRAL_DETAILS = [
    "Some features work well while others feel unfinished.",
    "The quality is acceptable but not remarkable.",
    "It arrived on time, packaging was fine.",
    "Instructions were a bit unclear in places.",
    "It works as described, though nothing stands out.",
    "Price seems fair, though I've seen similar options elsewhere.",
    "A few minor issues, but nothing that ruins the experience.",
    "It's comparable to other products I've used in the past.",
]

NEUTRAL_CLOSERS = [
    "Might consider other options next time.", "Would consider buying again if on sale.",
    "It's a reasonable middle-of-the-road choice.", "Neutral overall, no strong opinion either way.",
    "Could go either way on repurchasing.", "It's okay for casual/light use.",
]

INTENSIFIER_TAGS = ["", " Honestly.", " Just my two cents.", " YMMV.", " Take it or leave it.", " That's my honest review."]


def build_review(openers, details, closers, min_details=1, max_details=3):
    noun = random.choice(PRODUCT_NOUNS)
    opener = random.choice(openers).format(noun=noun)
    n = random.randint(min_details, max_details)
    detail_sentences = random.sample(details, k=min(n, len(details)))
    closer = random.choice(closers)
    tag = random.choice(INTENSIFIER_TAGS)
    parts = [opener] + detail_sentences + [closer]
    text = " ".join(parts) + tag
    return text.strip()


def rating_for_sentiment(sentiment):
    if sentiment == "positive":
        return random.choice([4, 5, 5, 5])
    if sentiment == "negative":
        return random.choice([1, 1, 2, 2])
    return random.choice([3, 3, 4])


TYPOS = {
    "the": ["teh", "hte"], "and": ["adn"], "quality": ["qualty"],
    "definitely": ["definately"], "recommend": ["recomend"],
    "product": ["prodcut"], "really": ["realy"],
}


def inject_typo(text, prob=0.08):
    """Randomly misspell a few common words to mimic real user-generated text."""
    words = text.split()
    for i, w in enumerate(words):
        bare = w.strip(".,!?").lower()
        if bare in TYPOS and random.random() < prob:
            words[i] = w.replace(bare, random.choice(TYPOS[bare]))
    return " ".join(words)


def make_ambiguous_review():
    """
    Blend a positive-leaning detail with a negative-leaning detail so a
    meaningful fraction of reviews sit in genuinely mixed/borderline territory
    (mirrors real-world review data, e.g. 3-star 'it's fine but...' reviews).
    """
    noun = random.choice(PRODUCT_NOUNS)
    pos_bit = random.choice(POSITIVE_DETAILS)
    neg_bit = random.choice(NEGATIVE_DETAILS)
    opener = f"This {noun} has some ups and downs."
    text = f"{opener} {pos_bit} However, {neg_bit.lower()}"
    return text


def generate_dataset(n_per_class=1000, noise_level=0.06, ambiguous_frac=0.05):
    rows = []
    for _ in range(n_per_class):
        review = build_review(POSITIVE_OPENERS, POSITIVE_DETAILS, POSITIVE_CLOSERS)
        rows.append((review, "positive", rating_for_sentiment("positive"), random.choice(CATEGORIES)))
    for _ in range(n_per_class):
        review = build_review(NEGATIVE_OPENERS, NEGATIVE_DETAILS, NEGATIVE_CLOSERS)
        rows.append((review, "negative", rating_for_sentiment("negative"), random.choice(CATEGORIES)))
    for _ in range(n_per_class):
        review = build_review(NEUTRAL_OPENERS, NEUTRAL_DETAILS, NEUTRAL_CLOSERS)
        rows.append((review, "neutral", rating_for_sentiment("neutral"), random.choice(CATEGORIES)))

    # Add genuinely ambiguous/mixed-sentiment reviews labeled neutral -
    # these overlap vocabulary with both positive and negative classes.
    n_ambiguous = int(n_per_class * ambiguous_frac * 3)
    for _ in range(n_ambiguous):
        review = make_ambiguous_review()
        rows.append((review, "neutral", 3, random.choice(CATEGORIES)))

    df = pd.DataFrame(rows, columns=["review", "sentiment", "rating", "category"])

    # Typos to mimic real user-generated text noise
    df["review"] = df["review"].apply(lambda t: inject_typo(t, prob=noise_level))

    # Small fraction of intentional label noise (~3%), as real labeled
    # datasets are rarely perfectly clean (mislabeled star ratings etc.)
    flip_idx = df.sample(frac=0.03, random_state=7).index
    sentiments = ["positive", "negative", "neutral"]
    for idx in flip_idx:
        current = df.at[idx, "sentiment"]
        choices = [s for s in sentiments if s != current]
        df.at[idx, "sentiment"] = random.choice(choices)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    df.drop_duplicates(subset="review", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


if __name__ == "__main__":
    df = generate_dataset(n_per_class=1200)
    df.to_csv("data/product_reviews.csv", index=False)
    print(f"Generated {len(df)} reviews -> data/product_reviews.csv")
    print(df["sentiment"].value_counts())
