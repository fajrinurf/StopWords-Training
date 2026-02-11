"""
Indonesian NLP Toolkit Package.
"""

from .preprocessing import (
    get_stopwords,
    remove_stopwords,
    stemming_text,
    text_preprocessing,
    tokenize_clean,
)
from .vectorization import compute_tfidf

__version__ = "0.1.0"
