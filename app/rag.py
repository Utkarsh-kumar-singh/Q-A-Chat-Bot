from app.services.retriever import Retriever
from app.services.llm import GeminiClient


retriever = Retriever()
llm = GeminiClient()


def ask_question(question):

    docs = retriever.search(question)

    context = "\n\n".join(
        doc["content"]
        for doc in docs
    )

    prompt = f"""
You are a Python expert.

Use the retrieved StackOverflow questions as context.

Context:
{context}

User Question:
{question}

Answer clearly and concisely.
"""

    answer = llm.generate(prompt)

    return {
        "answer": answer,
        "sources": [
            doc["title"]
            for doc in docs
        ]
    }