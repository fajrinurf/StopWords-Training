# API Reference

## Preprocessing

Functions for cleaning and tokenizing Indonesian text.

### tokenize_clean

```python
tokenize_clean(text: str) -> List[str]
```

Removes non-alphabetic characters and tokenizes text.

### remove_stopwords

```python
remove_stopwords(tokenized_text: List[str]) -> List[str]
```

Removes Indonesian stopwords using NLTK corpus.

### stemming_text

```python
stemming_text(tokenized_text: List[str]) -> List[str]
```

Stems tokens using Sastrawi library.

### text_preprocessing

```python
text_preprocessing(text: str) -> List[str]
```

Full pipeline: Tokenize -> Clean -> Remove Stopwords -> Stem.

## Vectorization

### compute_tfidf

```python
compute_tfidf(corpus: List[str], max_df=0.8, min_df=0.2, max_features=200000, ngram_range=(1, 3)) -> Dict[str, Any]
```

Computes TF-IDF matrix for a corpus of documents.
