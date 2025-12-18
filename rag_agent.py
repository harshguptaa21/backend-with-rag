#!/usr/bin/env python3
"""
⚡ rag_agent.py — Azure RAG Pipeline (Plan → Retrieve → Answer → Reflect)

Purpose:
--------
Implements a complete RAG (Retrieval-Augmented Generation) agent workflow
using LangChain, Azure OpenAI (GPT-4o), and ChromaDB.

Steps:
1️⃣ Plan    → Determine if retrieval is required.
2️⃣ Retrieve → Fetch relevant document chunks using Chroma.
3️⃣ Answer   → Generate an answer with Azure GPT-4o using the retrieved context.
4️⃣ Reflect  → Check if the generated answer is relevant and complete.

Usage Example:
--------------
python rag_agent.py --data ./data --persist_dir ./chroma_db --question "What are the benefits of renewable energy?"

Environment Variables (.env):
-----------------------------
AZURE_OPENAI_API_KEY=<your key>
AZURE_OPENAI_ENDPOINT=<your endpoint>
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-08-01-preview
"""

# =========================
# 🔹 Python Standard Imports
# =========================

import os                 # Handles environment variables & paths
import argparse           # For command-line interface (CLI)
import json               # To output final results in JSON format
from pathlib import Path  # For easy, OS-independent file handling
from dotenv import load_dotenv  # To load Azure credentials from .env
from typing import List, Dict   # Type hints for readability

# =========================
# 📄 Text Extraction
# =========================
# PyPDF2 extracts text from PDF pages
import PyPDF2

# =========================
# 🧠 Embeddings & Math
# =========================
# SentenceTransformer creates numerical vector embeddings from text
from sentence_transformers import SentenceTransformer
import numpy as np  # Used for cosine similarity calculations

# =========================
# 🧩 LangChain + Chroma Integration
# =========================
# Community modules are separated in LangChain v0.3+
from langchain_community.vectorstores import Chroma  # Chroma vector DB for retrieval
from langchain_community.docstore.document import Document  # Document wrapper for text chunks
from langchain_community.embeddings import HuggingFaceEmbeddings  # Backup embedding format

# =========================
# 🤖 Azure OpenAI LLM
# =========================
# Provides access to Azure GPT-4o for generating context-based answers
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage  # Defines chat message structure

# =========================
# ⚙️ Utilities
# =========================
from tqdm import tqdm  # For progress bars (not critical, used for ingestion logs)
import hashlib         # Used for hashing text chunks (optional)
import sys
import time            # To measure total runtime

# =========================
# 🌍 Environment Setup
# =========================
# Loads environment variables (API keys, endpoints) from .env
load_dotenv()

# =========================
# ⚙️ Configuration Constants
# =========================
SENTENCE_MODEL_NAME = "all-MiniLM-L6-v2"  # Lightweight, accurate embedding model
DEFAULT_CHUNK_SIZE = 1000                 # Document chunking length (characters)
DEFAULT_K = 3                             # Default number of docs to retrieve per query


# ======================================================
# 📚 Helper Functions — Loading and Chunking Documents
# ======================================================

# Reads a plain text (.txt) file
def load_text_file(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

# Extracts text from PDF files, page by page
def load_pdf_file(path: Path) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i in range(len(reader.pages)):
            try:
                p = reader.pages[i]
                extracted = p.extract_text() or ""
                text.append(extracted)
            except Exception as e:
                print(f"[WARN] Failed extracting page {i} of {path}: {e}")
    return "\n".join(text)


# Ingests and chunks documents for retrieval
def ingest_documents(data_dir: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> List[Document]:
    """
    Loads all .txt/.pdf files, splits them into smaller chunks, 
    and wraps each chunk into a LangChain Document with metadata.
    """
    data_path = Path(data_dir)
    if not data_path.exists() or not data_path.is_dir():
        raise FileNotFoundError(f"Data directory {data_dir} does not exist.")
    
    docs = []
    for p in sorted(data_path.rglob("*")):
        if p.suffix.lower() not in [".txt", ".pdf"]:
            continue
        raw = load_text_file(p) if p.suffix.lower() == ".txt" else load_pdf_file(p)
        # Split into small pieces for efficient retrieval
        for i in range(0, len(raw), chunk_size):
            chunk = raw[i:i+chunk_size].strip()
            if chunk:
                metadata = {"source": str(p), "chunk_index": i // chunk_size}
                docs.append(Document(page_content=chunk, metadata=metadata))
    print(f"[INGEST] Loaded {len(docs)} document chunks from {data_dir}")
    return docs


# ======================================================
# 🧬 Embedding Class — Using SentenceTransformers
# ======================================================

class SbertEmbedder:
    """Encapsulates SentenceTransformer for generating embeddings."""

    def __init__(self, model_name: str = SENTENCE_MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds multiple text chunks (for storing in Chroma)."""
        return [emb.tolist() for emb in self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)]

    def embed_query(self, text: str) -> List[float]:
        """Embeds a single query string (for similarity search)."""
        emb = self.model.encode(text, convert_to_numpy=True)
        return emb.tolist()


# ======================================================
# 💾 Build or Load Chroma Vector Database
# ======================================================

def build_or_load_chroma(docs: List[Document], persist_dir: str, embedder: SbertEmbedder):
    """
    Builds a new Chroma vector DB or loads an existing one from disk.
    Uses SBERT embeddings to represent documents as dense vectors.
    """
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    # Wrap custom SBERT model to match LangChain's expected embedding API
    class _HFWrapper:
        def __init__(self, sb):
            self.sb = sb
        def embed_documents(self, texts): return self.sb.embed_documents(texts)
        def embed_query(self, text): return self.sb.embed_query(text)

    hf_wrapper = _HFWrapper(embedder)

    # Build a new Chroma DB if not found
    if not any(persist_path.iterdir()):
        print("[VECTORSTORE] Creating new Chroma DB (this may take a moment)...")
        vectordb = Chroma.from_documents(documents=docs, embedding=hf_wrapper, persist_directory=str(persist_path))
        vectordb.persist()
        print("[VECTORSTORE] Chroma DB created and persisted at", persist_path)
    else:
        print("[VECTORSTORE] Loading existing Chroma DB from", persist_path)
        vectordb = Chroma(persist_directory=str(persist_path), embedding=hf_wrapper)
    return vectordb


# ======================================================
# 🧩 Plan Node — Query Understanding
# ======================================================

def plan_node(question: str) -> Dict:
    """
    Determines whether the query requires document retrieval.
    Simple heuristic: if query is short or a greeting, skip retrieval.
    """
    q = question.strip().lower()
    trivial = {"hi", "hello", "hey", "status"}
    needs_retrieval = not (q in trivial or len(q.split()) <= 1)
    plan = {"question": question, "needs_retrieval": needs_retrieval, "k": DEFAULT_K}
    print(f"[PLAN] needs_retrieval={plan['needs_retrieval']} k={plan['k']}")
    return plan


# ======================================================
# 🔍 Retrieve Node — Context Search
# ======================================================

def retrieve_node(plan: Dict, vectordb: Chroma, k: int = DEFAULT_K) -> List[Document]:
    """Searches Chroma for top-k relevant document chunks."""
    if not plan["needs_retrieval"]:
        print("[RETRIEVE] Plan says retrieval not needed.")
        return []
    
    q = plan["question"]
    print(f"[RETRIEVE] Searching Chroma for top-{k} docs for query: {q}")
    results = vectordb.similarity_search(q, k=k)
    print(f"[RETRIEVE] Retrieved {len(results)} docs.")
    for i, r in enumerate(results):
        src = r.metadata.get("source", "unknown")
        snippet = r.page_content[:200].replace("\n", " ")
        print(f"  - Doc#{i+1}: source={src}, snippet='{snippet}...'")
    return results


# ======================================================
# 💬 Answer Node — Azure GPT-4o Response
# ======================================================

def answer_node(question: str, retrieved_docs: List[Document]) -> str:
    """
    Uses Azure GPT-4o to generate a concise answer with document citations.
    """
    # Prepare system prompt
    system_text = (
        "You are an assistant that answers user questions using the provided context. "
        "Be concise and cite document sources inline in square brackets like [source]. "
        "If the answer is not present in the provided context, say you don't know."
    )
    system_msg = SystemMessage(content=system_text)

    # Combine retrieved docs into one context
    context_text = "\n\n".join([f"[{d.metadata.get('source', 'doc')}] {d.page_content}" for d in retrieved_docs])
    human_text = f"Question:\n{question}\n\nContext:\n{context_text}\n\nAnswer concisely and cite sources."
    human_msg = HumanMessage(content=human_text)

    # Load Azure credentials
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
    azure_version = os.getenv("AZURE_OPENAI_API_VERSION")
    azure_key = os.getenv("AZURE_OPENAI_API_KEY")

    if not all([azure_endpoint, azure_deployment, azure_key]):
        raise RuntimeError("Missing Azure credentials in .env")

    print("[ANSWER] Calling Azure Chat model to generate the answer...")
    model = AzureChatOpenAI(
        azure_endpoint=azure_endpoint,
        azure_deployment=azure_deployment,
        openai_api_version=azure_version,
        api_key=azure_key,
        temperature=0.0
    )

    resp = model.invoke([system_msg, human_msg])
    answer_text = getattr(resp, "content", str(resp))
    print("[ANSWER] Generated answer preview:", answer_text[:300], "...")
    return answer_text


# ======================================================
# 🪞 Reflect Node — Answer Validation
# ======================================================

def reflect_node(question: str, answer: str, retrieved_docs: List[Document], embedder: SbertEmbedder) -> Dict:
    """Evaluates the relevance of the generated answer."""
    print("[REFLECT] Evaluating answer relevance using cosine similarity...")

    # Embed question and answer
    q_emb = np.array(embedder.embed_query(question))
    a_emb = np.array(embedder.embed_query(answer))

    # Cosine similarity helper
    def cos_sim(u, v):
        if np.linalg.norm(u) == 0 or np.linalg.norm(v) == 0:
            return 0.0
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))

    # Compute similarity
    answer_score = cos_sim(q_emb, a_emb)
    doc_scores = [cos_sim(q_emb, np.array(embedder.embed_query(d.page_content))) for d in retrieved_docs]
    top_doc_score = max(doc_scores) if doc_scores else 0.0

    # Decide verdict
    verdict = "relevant"
    if answer_score < 0.12:
        verdict = "not_relevant"
    elif top_doc_score > 0 and answer_score < 0.8 * top_doc_score:
        verdict = "maybe_incomplete"

    details = {
        "question_answer_cosine": answer_score,
        "top_doc_cosine": top_doc_score,
        "num_retrieved": len(retrieved_docs)
    }
    print(f"[REFLECT] verdict={verdict}, details={details}")
    return {"verdict": verdict, "details": details}


# ======================================================
# 🧩 Orchestration Function — Runs the Full RAG Pipeline
# ======================================================

def run_agent(question: str, data_dir: str, persist_dir: str, chunk_size: int = DEFAULT_CHUNK_SIZE, k: int = DEFAULT_K):
    """Coordinates the full RAG process from ingestion to reflection."""
    start_time = time.time()

    # Step 1: Load and chunk documents
    docs = ingest_documents(data_dir, chunk_size)
    if not docs:
        print("[ERROR] No documents found in data directory.")
        return

    # Step 2: Create embeddings
    embedder = SbertEmbedder(SENTENCE_MODEL_NAME)

    # Step 3: Build or load vector store
    vectordb = build_or_load_chroma(docs, persist_dir, embedder)

    # Step 4: Planning
    plan = plan_node(question)
    plan["k"] = k

    # Step 5: Retrieval
    retrieved = retrieve_node(plan, vectordb, k)

    # Step 6: Answer generation
    answer_text = answer_node(question, retrieved)

    # Step 7: Reflection
    reflection = reflect_node(question, answer_text, retrieved, embedder)

    # Step 8: Output summary
    output = {
        "question": question,
        "answer": answer_text,
        "reflect": reflection,
        "retrieved_sources": [d.metadata.get("source", "") for d in retrieved],
        "elapsed_seconds": time.time() - start_time
    }

    print("\n=== FINAL OUTPUT ===")
    print(json.dumps({
        "question": question,
        "answer_snippet": answer_text[:300],
        "reflect": reflection,
        "retrieved_sources": output["retrieved_sources"]
    }, indent=2))
    return output


# ======================================================
# 🧰 Command-Line Interface (CLI)
# ======================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG agent (plan -> retrieve -> answer -> reflect)")
    parser.add_argument("--data", type=str, default="./data", help="Directory with .txt/.pdf files")
    parser.add_argument("--persist_dir", type=str, default="./chroma_db", help="Chroma DB persist directory")
    parser.add_argument("--question", type=str, default=None, help="Question to ask (will prompt if omitted)")
    parser.add_argument("--chunk_size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size (characters)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Top-k docs to retrieve")
    args = parser.parse_args()

    q = args.question or input("Enter your question: ").strip()
    run_agent(q, data_dir=args.data, persist_dir=args.persist_dir, chunk_size=args.chunk_size, k=args.k)
