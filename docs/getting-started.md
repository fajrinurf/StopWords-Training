# Getting Started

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

## Usage

### Using the Package

```python
from indonesian_nlp import text_preprocessing, compute_tfidf

text = "Saya pergi ke pasar."
tokens = text_preprocessing(text)
print(tokens)
```

### Running the UI

```bash
make run-ui
```

### Running the API

```bash
make run-api
```
