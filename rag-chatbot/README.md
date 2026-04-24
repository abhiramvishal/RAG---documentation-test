# RAG Chatbot Scaffold

This scaffold is generated from `files/rag-chatbot-guide.md` and includes:

- Document ingestion (`ingest.py`)
- RAG chain with Groq + FAISS + local embeddings (`chain.py`)
- Optional guardrails + logging (`guardrails.py`, `logger.py`)
- Gradio UI (`app.py`)
- FastAPI API (`api.py`)
- Incremental ingestion helper (`ingest_incremental.py`)

## 1) Setup

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2) Configure environment

1. Copy `.env.example` to `.env` (already scaffolded).
2. Set `GROQ_API_KEY` in `.env`.

## 3) Add documents

Put supported files in `data/`:

- `.pdf`
- `.txt`
- `.docx`

## 4) Build vectorstore

```bash
python ingest.py
```

## 5) Run interfaces

Gradio:

```bash
python app.py
```

FastAPI:

```bash
python api.py
```

## Notes

- First ingestion downloads the embedding model (`all-MiniLM-L6-v2`).
- Ensure you run commands from the `rag-chatbot` directory.
