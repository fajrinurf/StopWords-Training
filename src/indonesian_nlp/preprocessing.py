"""
Module for text preprocessing tasks including tokenization, cleaning,
stopword removal, and stemming for Indonesian language.
"""

import re
from typing import List

import nltk
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


# Ensure NLTK resources are available
def download_nltk_resources():
    """Download required NLTK resources if not already present."""
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
        nltk.download("punkt_tab")

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


def get_stopwords() -> List[str]:
    """Retrieve Indonesian stopwords from NLTK."""
    download_nltk_resources()
    return nltk.corpus.stopwords.words("indonesian")


def tokenize_clean(text: str) -> List[str]:
    """
    Tokenizes text and removes non-alphabetic characters.

    Args:
        text (str): Input text string.

    Returns:
        List[str]: List of clean tokens.
    """
    download_nltk_resources()

    # Tokenization
    tokens = []
    for sent in nltk.sent_tokenize(text):
        for word in nltk.word_tokenize(sent):
            tokens.append(word.lower())

    # Clean tokens (remove numeric and punctuation)
    filtered_tokens = []
    for token in tokens:
        if re.search("[a-zA-Z]", token):
            filtered_tokens.append(token)

    return filtered_tokens


def remove_stopwords(
    tokenized_text: List[str], stopwords: List[str] = None
) -> List[str]:
    """
    Removes stopwords from a list of tokens.

    Args:
        tokenized_text (List[str]): List of tokens.
        stopwords (List[str], optional): List of stopwords. Defaults to NLTK Indonesian stopwords.

    Returns:
        List[str]: List of tokens without stopwords.
    """
    if stopwords is None:
        stopwords = get_stopwords()

    cleaned_tokens = []
    for token in tokenized_text:
        if token not in stopwords:
            cleaned_tokens.append(token)

    return cleaned_tokens


def stemming_text(tokenized_text: List[str]) -> List[str]:
    """
    Applies stemming to a list of tokens using Sastrawi.

    Args:
        tokenized_text (List[str]): List of tokens.

    Returns:
        List[str]: List of stemmed tokens.
    """
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()

    stems = []
    for token in tokenized_text:
        stems.append(stemmer.stem(token))

    return stems


def text_preprocessing(text: str) -> List[str]:
    """
    Full preprocessing pipeline: Tokenize -> Clean -> Remove Stopwords -> Stem.

    Args:
        text (str): Input text string.

    Returns:
        List[str]: List of preprocessed tokens.
    """
    prep01 = tokenize_clean(text)
    prep02 = remove_stopwords(prep01)
    prep03 = stemming_text(prep02)

    return prep03
