from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

embedding = model.encode(
    "What is Python?"
)

print(len(embedding))