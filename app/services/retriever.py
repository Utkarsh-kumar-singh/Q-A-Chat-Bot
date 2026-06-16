import faiss
import pickle

from sentence_transformers import SentenceTransformer

from app.config import (
    FAISS_INDEX_PATH,
    DOCUMENTS_PATH,
    EMBEDDING_MODEL
)


class Retriever:

    def __init__(self):

        self.index = faiss.read_index(
            FAISS_INDEX_PATH
        )

        with open(
            DOCUMENTS_PATH,
            "rb"
        ) as f:

            self.documents = pickle.load(f)

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

    def search(self, query, k=3):

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        distances, indices = self.index.search(
            query_embedding.astype("float32"),
            k
        )

        results = []

        for idx in indices[0]:
            results.append(
                self.documents[idx]
            )

        return results