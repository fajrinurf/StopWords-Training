"""
FastAPI application for Indonesian NLP Toolkit.
"""

from typing import List

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from indonesian_nlp.preprocessing import text_preprocessing
from indonesian_nlp.vectorization import compute_tfidf

app = FastAPI(
    title="Indonesian NLP API",
    description="API for preprocessing and TF-IDF vectorization of Indonesian text.",
    version="0.1.0",
)


class TextRequest(BaseModel):
    """Request model for text preprocessing."""

    text: str


class CorpusRequest(BaseModel):
    """Request model for corpus vectorization."""

    corpus: List[str]
    max_df: float = 0.8
    min_df: float = 0.2
    max_features: int = 200000


@app.get("/")
def read_root():
    """Root endpoint."""
    return {"message": "Welcome to Indonesian NLP API. Use /docs for documentation."}


@app.post("/preprocess")
def preprocess(request: TextRequest):
    """
    Preprocess a single text string: Tokenize -> Clean -> Remove Stopwords -> Stem.
    """
    try:
        tokens = text_preprocessing(request.text)
        return {"tokens": tokens}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/vectorize")
def vectorize(request: CorpusRequest):
    """
    Compute TF-IDF for a corpus of documents.
    """
    try:
        result = compute_tfidf(
            request.corpus,
            max_df=request.max_df,
            min_df=request.min_df,
            max_features=request.max_features,
        )

        if result["matrix"] is None:
            return {
                "message": "Vectorization failed or resulted in empty vocabulary.",
                "feature_names": [],
                "idf_values": [],
                "matrix": [],
            }

        # Convert sparse matrix to dense list for JSON serialization
        matrix_dense = result["matrix"].toarray().tolist()

        return {
            "feature_names": result["feature_names"].tolist(),
            "idf_values": result["idf_values"].tolist(),
            "matrix": matrix_dense,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
