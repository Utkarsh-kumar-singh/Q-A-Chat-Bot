# Python QA RAG System

A Retrieval-Augmented Generation (RAG) system that answers Python programming questions using Stack Overflow data, FAISS vector search, and Google Gemini.

## Features

* Semantic search using BGE embeddings
* FAISS vector database
* Gemini 2.5 Flash for answer generation
* Source attribution
* FastAPI REST API
* Swagger documentation
* Docker support
* Built using UV package manager

## Architecture

User Question
↓
BGE Embedding Model
↓
FAISS Similarity Search
↓
Top Relevant StackOverflow Questions
↓
Gemini 2.5 Flash
↓
Final Answer + Sources

## Project Structure

```text
app/
├── services/
│   ├── llm.py
│   └── retriever.py
├── config.py
├── main.py
├── rag.py
└── schemas.py

data/
├── python_questions.csv

vectorstore/
├── index.faiss
└── documents.pkl

scripts/
├── build_index.py
├── query_index.py
├── test_embedding.py
├── test_gemini.py
└── test_rag.py

tests/
├── test_api.py
```

## Setup

### Clone Repository

```bash
git clone <repo-url>
cd Assessment
```

### Install Dependencies

```bash
uv sync
```

### Configure Environment

Create `.env`

```env
GOOGLE_API_KEY=your_api_key_here
```

### Build Vector Database

```bash
uv run python scripts/build_index.py
```

### Run API

```bash
uv run uvicorn app.main:app --reload
```

## API Endpoints

### Health Check

GET /health

### Ask Question

POST /ask

Request:

```json
{
  "question": "How do I reverse a Python list?"
}
```

Response:

```json
{
  "answer": "...",
  "sources": [
    "Source 1",
    "Source 2"
  ]
}
```

## Swagger Documentation

Open:

http://127.0.0.1:8000/docs

## Technologies Used

* Python
* FastAPI
* FAISS
* Sentence Transformers
* Google Gemini
* UV
* Pandas
* BeautifulSoup

```
```
