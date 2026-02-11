"""
CLI for Indonesian NLP Toolkit.
"""

import json

import typer

from indonesian_nlp.preprocessing import text_preprocessing
from indonesian_nlp.vectorization import compute_tfidf

app = typer.Typer(help="CLI for Indonesian NLP Preprocessing and Vectorization.")


@app.command()
def preprocess(text: str):
    """
    Preprocess a single text string.
    """
    try:
        tokens = text_preprocessing(text)
        typer.echo(json.dumps(tokens, indent=2))
    except Exception as e:  # pylint: disable=broad-exception-caught
        typer.echo(f"Error: {e}", err=True)


@app.command()
def vectorize(
    file_path: str = typer.Argument(
        ..., help="Path to a text file containing documents (one per line)."
    ),
    max_df: float = typer.Option(0.8, help="Maximum document frequency."),
    min_df: float = typer.Option(0.2, help="Minimum document frequency."),
    max_features: int = typer.Option(200000, help="Maximum number of features."),
):
    """
    Compute TF-IDF for documents in a file.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            corpus = [line.strip() for line in f if line.strip()]

        if not corpus:
            typer.echo("Error: Empty corpus.", err=True)
            return

        result = compute_tfidf(
            corpus, max_df=max_df, min_df=min_df, max_features=max_features
        )

        if result["matrix"] is None:
            typer.echo("Vectorization resulted in empty vocabulary.", err=True)
            return

        output = {
            "feature_names": result["feature_names"].tolist(),
            "idf_values": result["idf_values"].tolist(),
            "matrix_shape": result["matrix"].shape,
        }

        typer.echo(json.dumps(output, indent=2))

    except Exception as e:  # pylint: disable=broad-exception-caught
        typer.echo(f"Error: {e}", err=True)


if __name__ == "__main__":
    app()
