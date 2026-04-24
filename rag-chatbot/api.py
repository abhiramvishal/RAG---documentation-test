from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from chain import ask, create_chain

app = FastAPI(title="RAG Chatbot API", version="1.0.0")

print("Loading RAG chain for API...")
chain = create_chain()
print("API ready.")


class QueryRequest(BaseModel):
    question: str
    user_id: str = "api-user"


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    blocked: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=QueryResponse)
def ask_question(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = ask(chain, request.question, user_id=request.user_id)
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        blocked=result["blocked"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
