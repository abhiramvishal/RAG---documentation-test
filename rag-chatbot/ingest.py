import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"


def load_documents(data_dir: str) -> list:
    """Load all supported documents from the data directory."""
    documents = []
    source_dir = Path(data_dir)

    # PDF files
    for pdf_file in source_dir.glob("*.pdf"):
        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())
        print(f"  Loaded: {pdf_file.name}")

    # TXT files
    for txt_file in source_dir.glob("*.txt"):
        loader = TextLoader(str(txt_file), encoding="utf-8")
        documents.extend(loader.load())
        print(f"  Loaded: {txt_file.name}")

    # DOCX files
    for docx_file in source_dir.glob("*.docx"):
        loader = Docx2txtLoader(str(docx_file))
        documents.extend(loader.load())
        print(f"  Loaded: {docx_file.name}")

    return documents


def split_documents(documents: list) -> list:
    """Split documents into chunks for embeddings."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def create_vectorstore(chunks: list) -> FAISS:
    """Create FAISS vectorstore from document chunks."""
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )
    return FAISS.from_documents(chunks, embeddings)


def ingest() -> None:
    """Run full ingestion pipeline."""
    print("=" * 50)
    print("RAG Document Ingestion")
    print("=" * 50)

    print("\n[1/3] Loading documents...")
    os.makedirs(DATA_DIR, exist_ok=True)
    documents = load_documents(DATA_DIR)
    if not documents:
        print(f"No documents found in '{DATA_DIR}/'. Add PDFs, TXT, or DOCX files.")
        return
    print(f"  Total documents loaded: {len(documents)}")

    print("\n[2/3] Splitting into chunks...")
    chunks = split_documents(documents)
    print(f"  Total chunks created: {len(chunks)}")

    print("\n[3/3] Creating embeddings and FAISS index...")
    print("  (First run downloads the embedding model, ~80MB)")
    vectorstore = create_vectorstore(chunks)
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    vectorstore.save_local(VECTORSTORE_DIR)
    print(f"  Vectorstore saved to '{VECTORSTORE_DIR}/'")
    print("\nIngestion complete.")


if __name__ == "__main__":
    ingest()
