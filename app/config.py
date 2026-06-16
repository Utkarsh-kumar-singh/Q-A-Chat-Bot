from dotenv import load_dotenv
import os

load_dotenv()

# API Key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found in .env file"
    )

# Paths
FAISS_INDEX_PATH = "vectorstore/index.faiss"
DOCUMENTS_PATH = "vectorstore/documents.pkl"

# Models
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GEMINI_MODEL = "gemini-2.5-flash"