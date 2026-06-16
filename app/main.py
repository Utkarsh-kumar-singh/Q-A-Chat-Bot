from fastapi import FastAPI, HTTPException

from app.rag import ask_question
from app.schemas import (
    AskRequest,
    AskResponse
)

app = FastAPI(
    title="Python QA RAG System",
    version="1.0.0"
)


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "vectorstore": "loaded",
        "model": "gemini-2.5-flash"
    }


@app.post(
    "/ask",
    response_model=AskResponse
)
def ask(request: AskRequest):

    try:

        result = ask_question(
            request.question
        )

        return AskResponse(
            answer=result["answer"],
            sources=result["sources"]
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )