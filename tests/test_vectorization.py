"""
Unit tests for vectorization module.
"""

from indonesian_nlp.vectorization import compute_tfidf


def test_compute_tfidf():
    """Test TF-IDF computation."""
    corpus = [
        "kucing kucing kucing hitam putih belang",
        "tikus belang",
        "tikus hitam",
        "tikus tikus tikus",
    ]

    result = compute_tfidf(corpus)

    assert result["matrix"] is not None
    assert result["vectorizer"] is not None
    assert len(result["feature_names"]) > 0
    assert len(result["idf_values"]) > 0

    # Check shape
    matrix = result["matrix"]
    assert matrix.shape[0] == 4  # 4 documents


def test_compute_tfidf_empty_corpus():
    """Test empty corpus."""
    result = compute_tfidf([])
    assert result["matrix"] is None
    assert result["feature_names"] == []


def test_compute_tfidf_custom_params():
    """Test custom parameters for TF-IDF."""
    corpus = ["A B C", "A B", "A"]
    # min_df=2 means terms must appear in at least 2 docs.
    # 'A' appears in 3, 'B' in 2, 'C' in 1.
    # So 'C' should be removed.
    # max_df=1.0 ensures 'A' is not removed due to high frequency.

    result = compute_tfidf(corpus, min_df=2, max_df=1.0, ngram_range=(1, 1))
    feature_names = result["feature_names"]

    assert "a" in feature_names
    assert "b" in feature_names
    assert "c" not in feature_names
