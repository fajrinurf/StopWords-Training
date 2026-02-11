"""
Streamlit UI for Indonesian NLP Toolkit.
"""

import pandas as pd
import streamlit as st

from indonesian_nlp.preprocessing import text_preprocessing
from indonesian_nlp.vectorization import compute_tfidf

st.title("Indonesian NLP Toolkit")
st.markdown(
    "Interactive tool for Indonesian text preprocessing and TF-IDF vectorization."
)

st.sidebar.header("Options")
mode = st.sidebar.radio("Select Mode", ["Text Preprocessing", "TF-IDF Vectorization"])

if mode == "Text Preprocessing":
    st.header("Text Preprocessing")
    st.write("Enter text below to clean, remove stopwords, and stem.")

    user_input = st.text_area(
        "Input Text", height=150, value="Budi dan Badu bermain bola di sekolah."
    )

    if st.button("Process"):
        with st.spinner("Processing..."):
            tokens = text_preprocessing(user_input)
            st.success("Preprocessing Complete!")
            st.subheader("Result (Tokens):")
            st.write(tokens)

elif mode == "TF-IDF Vectorization":
    st.header("TF-IDF Vectorization")
    st.write("Enter multiple documents (one per line) to compute TF-IDF.")

    DEFAULT_CORPUS = """Kucing berlari mengejar tikus
Tikus itu sangat cepat
Kucing suka makan ikan
"""
    corpus_input = st.text_area("Input Corpus", height=200, value=DEFAULT_CORPUS)

    # Parameters
    st.sidebar.subheader("Vectorization Parameters")
    max_df_param = st.sidebar.slider("Max DF", 0.0, 1.0, 0.8, 0.05)
    min_df_param = st.sidebar.slider("Min DF", 0.0, 1.0, 0.2, 0.05)
    max_features_param = st.sidebar.number_input("Max Features", 100, 200000, 2000)

    if st.button("Compute TF-IDF"):
        corpus = [line.strip() for line in corpus_input.split("\n") if line.strip()]

        if not corpus:
            st.warning("Please enter at least one document.")
        else:
            with st.spinner("Computing TF-IDF..."):
                result = compute_tfidf(
                    corpus,
                    max_df=max_df_param,
                    min_df=min_df_param,
                    max_features=max_features_param,
                )

                if result["matrix"] is None:
                    st.error(
                        "Vectorization resulted in empty vocabulary. Try adjusting parameters."
                    )
                else:
                    st.success("Vectorization Complete!")

                    feature_names = result["feature_names"]
                    matrix = result["matrix"].toarray()
                    idf_values = result["idf_values"]

                    # Display Results
                    st.subheader("Feature Names & IDF Values")
                    df_idf = pd.DataFrame(
                        {"Feature": feature_names, "IDF": idf_values}
                    ).sort_values(by="IDF")
                    st.dataframe(df_idf)

                    st.subheader("TF-IDF Matrix")
                    df_matrix = pd.DataFrame(matrix, columns=feature_names)
                    st.dataframe(df_matrix)

st.markdown("---")
st.markdown("Powered by `indonesian_nlp` package.")
