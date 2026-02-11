"""
Module for vectorization, specifically TF-IDF.
"""

from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import get_stopwords, text_preprocessing


def compute_tfidf(
    corpus: List[str],
    max_df=0.8,
    min_df=0.2,
    max_features=200000,
    ngram_range=(1, 3),
) -> Dict[str, Any]:
    """
    Computes TF-IDF for a given corpus.

    Args:
        corpus: List of strings (documents).
        max_df: Terms with document frequency > max_df will be removed.
        min_df: Terms with document frequency < min_df will be removed.
        max_features: Maximum vocabulary size.
        ngram_range: Tuple (min_n, max_n) for n-grams.

    Returns:
        A dictionary containing:
        - 'matrix': The TF-IDF matrix (sparse).
        - 'feature_names': List of feature names.
        - 'idf_values': List of IDF values.
        - 'vectorizer': The fitted TfidfVectorizer object.
    """
    stopwords = get_stopwords()

    tfidf = TfidfVectorizer(
        max_df=max_df,
        min_df=min_df,
        max_features=max_features,
        stop_words=stopwords,
        use_idf=True,
        tokenizer=text_preprocessing,
        ngram_range=ngram_range,
    )

    # Check if corpus is valid for vectorization (needs at least one document)
    if not corpus:
        return {
            "matrix": None,
            "feature_names": [],
            "idf_values": [],
            "vectorizer": None,
        }

    try:
        tfs = tfidf.fit_transform(corpus)
        feature_names = tfidf.get_feature_names_out()
        idf_values = tfidf.idf_

        return {
            "matrix": tfs,
            "feature_names": feature_names,
            "idf_values": idf_values,
            "vectorizer": tfidf,
        }
    except ValueError as e:
        # Handle cases where vocabulary might be empty due to aggressive filtering
        print(f"Warning: {e}")
        return {
            "matrix": None,
            "feature_names": [],
            "idf_values": [],
            "vectorizer": None,
        }
