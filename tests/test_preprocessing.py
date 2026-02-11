"""
Unit tests for preprocessing module.
"""

from indonesian_nlp.preprocessing import (
    remove_stopwords,
    stemming_text,
    text_preprocessing,
    tokenize_clean,
)


def test_tokenize_clean():
    """Test tokenization and cleaning."""
    text = "Budi dan Badu bermain bola di sekolah."
    tokens = tokenize_clean(text)
    assert tokens == ["budi", "dan", "badu", "bermain", "bola", "di", "sekolah"]


def test_remove_stopwords():
    """Test stopword removal."""
    tokens = ["budi", "dan", "badu", "bermain", "bola", "di", "sekolah"]
    cleaned = remove_stopwords(tokens)
    assert "dan" not in cleaned
    assert "di" not in cleaned
    assert cleaned == ["budi", "badu", "bermain", "bola", "sekolah"]


def test_stemming_text():
    """Test stemming."""
    tokens = ["budi", "badu", "bermain", "bola", "sekolah"]
    stemmed = stemming_text(tokens)
    assert stemmed == ["budi", "badu", "main", "bola", "sekolah"]


def test_text_preprocessing_integration():
    """Test full preprocessing pipeline."""
    text = "Apakah Romi dan Julia saling mencintai saat mereka berjumpa di persimpangan jalan?"
    result = text_preprocessing(text)
    # Expected result based on the original notebook logic
    expected = ["romi", "julia", "cinta", "jumpa", "simpang", "jalan"]
    assert result == expected
