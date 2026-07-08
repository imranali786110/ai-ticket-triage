"""
features.py

Text vectorisation for the ticket classifier.

Primary path: TF-IDF (fast, fully offline, strong baseline for
ticket-length text — no external model download required).

Optional enhanced path: sentence-transformer embeddings
(`all-MiniLM-L6-v2`), which typically improves accuracy on short,
varied free text by capturing semantic similarity rather than just
word overlap. Requires `pip install sentence-transformers` and an
internet connection on first run to fetch the pretrained model.
"""

from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_features(texts, max_features=5000, ngram_range=(1, 2)):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english",
        min_df=2,
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


def build_embedding_features(texts, model_name="all-MiniLM-L6-v2"):
    """
    Enhanced path — sentence-transformer embeddings instead of TF-IDF.
    Not exercised by the offline test suite (requires a model download);
    provided as the clear upgrade path for a production version.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    embeddings = model.encode(list(texts), show_progress_bar=True)
    return embeddings, model
