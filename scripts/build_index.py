from pathlib import Path
from bs4 import BeautifulSoup

import faiss
import pickle
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

DATA_PATH = Path("data/python_questions.csv")
VECTORSTORE_PATH = Path("vectorstore")


def clean_html(text):

    if pd.isna(text):
        return ""

    return BeautifulSoup(
        str(text),
        "html.parser"
    ).get_text(
        separator=" ",
        strip=True
    )


def create_document(row):

    title = str(row["Title"])

    body = clean_html(row["Body"])

    return {
        "id": str(row["Id"]),
        "title": title,
        "score": row["Score"],
        "content": f"""
Title:
{title}

Question:
{body}
"""
    }


def main():

    print("Loading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        encoding="latin1",
        nrows=5000
    )

    documents = []

    for _, row in df.iterrows():

        documents.append(
            create_document(row)
        )

    print(f"Documents: {len(documents)}")

    print("Loading embedding model...")

    model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    texts = [
        doc["content"]
        for doc in documents
    ]

    print("Creating embeddings...")

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print("Building FAISS index...")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(
        embeddings.astype("float32")
    )

    VECTORSTORE_PATH.mkdir(
        exist_ok=True
    )

    print("Saving FAISS index...")

    faiss.write_index(
        index,
        str(VECTORSTORE_PATH / "index.faiss")
    )

    with open(
        VECTORSTORE_PATH / "documents.pkl",
        "wb"
    ) as f:

        pickle.dump(
            documents,
            f
        )

    print("Done!")
    print(f"Vectors stored: {index.ntotal}")


if __name__ == "__main__":
    main()