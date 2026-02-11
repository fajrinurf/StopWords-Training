# Indonesian NLP Toolkit

An advanced, automated, and modern NLP toolkit for the Indonesian language. This project transforms a basic Jupyter Notebook into a production-ready Python package with an interactive UI (Streamlit), a REST API (FastAPI), and a CLI tool.

## Features

- **Text Preprocessing**: Tokenization, cleaning (removing punctuation/numbers), stopword removal (Indonesian), and stemming (Sastrawi).
- **TF-IDF Vectorization**: Compute term frequency-inverse document frequency matrices for your corpus.
- **Interactive UI**: A Streamlit app to visualize preprocessing and vectorization results.
- **REST API**: A FastAPI backend to integrate NLP capabilities into other applications.
- **CLI Tool**: Command-line interface for quick text processing.
- **Modern Development**: Fully tested (`pytest`), linted (`black`, `isort`), and documented (`mkdocs`).

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/indonesian-nlp/indonesian-nlp-toolkit.git
    cd indonesian-nlp-toolkit
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  Download required NLTK data (handled automatically by the package, but you can do it manually):
    ```bash
    python -m nltk.downloader punkt stopwords
    ```

## Usage

### 1. Interactive UI (Streamlit)

Launch the web interface to explore the toolkit interactively:

```bash
make run-ui
# or
PYTHONPATH=src streamlit run app/ui.py
```

Open your browser at `http://localhost:8501`.

### 2. REST API (FastAPI)

Start the API server:

```bash
make run-api
# or
PYTHONPATH=src uvicorn app.api:app --reload
```

The API will be available at `http://localhost:8000`. You can access the interactive documentation at `http://localhost:8000/docs`.

### 3. CLI Tool

Use the command-line interface:

```bash
# Preprocess a sentence
PYTHONPATH=src python src/indonesian_nlp/cli.py preprocess "Kucing berlari mengejar tikus"

# Vectorize a file (one document per line)
PYTHONPATH=src python src/indonesian_nlp/cli.py vectorize path/to/corpus.txt
```

### 4. Python Package

You can use the library directly in your Python code:

```python
from indonesian_nlp import tokenize_clean, remove_stopwords, compute_tfidf

text = "Kucing berlari mengejar tikus"
tokens = tokenize_clean(text)
cleaned = remove_stopwords(tokens)

corpus = ["Kucing berlari", "Tikus lari"]
result = compute_tfidf(corpus)
print(result['matrix'])
```

## Development

### Running Tests

Run the test suite with coverage report:

```bash
make test
```

### Linting and Formatting

Check code quality:

```bash
make lint
```

Format code:

```bash
make format
```

### Documentation

Build the documentation site:

```bash
make docs
```

## Structure

- `src/indonesian_nlp/`: Core library code.
- `app/`: Application entry points (API and UI).
- `tests/`: Unit tests.
- `docs/`: Documentation source files.

## License

MIT
