import faiss
import pickle
import numpy as np

from sentence_transformers import SentenceTransformer

INDEX_PATH = "vectorstore/index.faiss"
DOCS_PATH = "vectorstore/documents.pkl"


def main():

    print("Loading FAISS index...")

    index = faiss.read_index(INDEX_PATH)

    print("Loading documents...")

    with open(DOCS_PATH, "rb") as f:
        documents = pickle.load(f)

    print("Loading embedding model...")

    model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    query = input("\nEnter Question: ")

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    distances, indices = index.search(
        query_embedding.astype("float32"),
        k=3
    )

    print("\nTop 3 Results:\n")

    for rank, idx in enumerate(indices[0], start=1):

        doc = documents[idx]

        print("=" * 80)
        print(f"Result {rank}")
        print(f"Title: {doc['title']}")
        print(f"Score: {doc['score']}")
        print()
        print(doc["content"][:1000])
        print()


if __name__ == "__main__":
    main()