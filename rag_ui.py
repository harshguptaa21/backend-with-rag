# -------------------------------------------
# ⚡ Azure RAG Q&A Agent using LangChain + Streamlit
# -------------------------------------------
# This application lets users ask questions about local documents.
# It retrieves relevant chunks (using Chroma vector search) and generates an answer
# with Azure GPT-4o, including a reflection step to check relevance.
# -------------------------------------------


# ============================
# 🔹 Importing Dependencies
# ============================

# Streamlit provides the interactive web interface for the RAG app
import streamlit as st

# OS & Time are used for file management and measuring execution speed
import os
import time

# dotenv loads environment variables (like Azure API keys) from the .env file
from dotenv import load_dotenv

# Pathlib helps in handling file paths across operating systems
from pathlib import Path

# Typing provides type hints for better code readability and debugging
from typing import List, Dict


# ============================
# 🧠 Core Machine Learning Imports
# ============================

# SentenceTransformer provides local embeddings (text → numeric vectors)
from sentence_transformers import SentenceTransformer

# NumPy helps with vector math (cosine similarity in reflection step)
import numpy as np

# PyPDF2 is used to extract text from PDF documents
import PyPDF2


# ============================
# 🧩 LangChain + Azure + Chroma Imports
# ============================

# Chroma is the vector database used for storing and retrieving text embeddings
from langchain_chroma import Chroma

# AzureChatOpenAI is the LangChain connector for Azure OpenAI GPT models
from langchain_openai import AzureChatOpenAI

# HumanMessage and SystemMessage define the structure of prompts to the LLM
from langchain_core.messages import HumanMessage, SystemMessage

# HuggingFaceEmbeddings (not directly used here but part of embedding compatibility)
from langchain_community.embeddings import HuggingFaceEmbeddings

# Document is LangChain’s standard format for handling text chunks
from langchain_community.docstore.document import Document


# ============================
# 🌍 Environment Setup
# ============================
# Loads API keys and endpoint details from the .env file
# This allows you to keep credentials secure and out of the code
load_dotenv()


# ============================
# 📚 Helper Functions
# ============================

# Reads the content of a .txt file and returns it as a string
def load_text_file(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


# Extracts all text from a PDF using PyPDF2
def load_pdf_file(path: Path) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            txt = page.extract_text() or ""
            text.append(txt)
    return "\n".join(text)


# Ingests all documents (txt/pdf) in a given directory,
# splits them into smaller chunks for better retrieval accuracy,
# and converts each chunk into a LangChain Document object.
def ingest_documents(data_dir: str, chunk_size: int = 1000) -> List[Document]:
    data_path = Path(data_dir)
    docs = []
    for p in data_path.rglob("*"):
        if p.suffix.lower() in [".txt", ".pdf"]:
            content = load_text_file(p) if p.suffix.lower() == ".txt" else load_pdf_file(p)
            for i in range(0, len(content), chunk_size):
                chunk = content[i:i+chunk_size].strip()
                if chunk:
                    docs.append(Document(page_content=chunk, metadata={"source": str(p), "chunk_index": i // chunk_size}))
    return docs


# ============================
# 🔹 Sentence-BERT Embedding Class
# ============================

# Converts text into numerical vectors using SentenceTransformer.
# This enables similarity-based retrieval using Chroma.
class SbertEmbedder:
    def __init__(self):
        # all-MiniLM-L6-v2 is lightweight but accurate — ideal for local embedding
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    # Encodes multiple documents (for Chroma DB storage)
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [e.tolist() for e in self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)]

    # Encodes a single query (the user’s question)
    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()


# ============================
# 💾 Chroma Database Builder
# ============================

# Builds or loads a Chroma vector database.
# This database stores document embeddings for fast similarity search.
def build_chroma(docs: List[Document], persist_dir: str, embedder: SbertEmbedder):
    # Wraps the SBERT embedder in a format Chroma expects
    class _HFWrapper:
        def __init__(self, sb):
            self.sb = sb
        def embed_documents(self, texts): return self.sb.embed_documents(texts)
        def embed_query(self, text): return self.sb.embed_query(text)

    hf_wrapper = _HFWrapper(embedder)
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    # If no Chroma database exists, create one from documents
    if not any(persist_path.iterdir()):
        vectordb = Chroma.from_documents(docs, embedding_function=hf_wrapper, persist_directory=str(persist_path))
    else:
        # Otherwise, just load existing one to save time
        vectordb = Chroma(persist_directory=str(persist_path), embedding_function=hf_wrapper)
    return vectordb


# ============================
# 💬 Answer Generation (Azure GPT-4o)
# ============================

# Uses Azure GPT-4o to generate an answer based on retrieved documents.
# It combines the user question and relevant document chunks into a prompt.
def generate_answer(question: str, retrieved_docs: List[Document]) -> str:
    # Combine all retrieved docs into a single context string
    context = "\n\n".join([f"[{d.metadata['source']}]\n{d.page_content}" for d in retrieved_docs])
    # System message defines GPT’s behavior and instruction style
    system_msg = SystemMessage(content="You are an assistant that answers questions using provided context and cites sources.")
    # Human message includes the user’s question and the retrieved context
    human_msg = HumanMessage(content=f"Question:\n{question}\n\nContext:\n{context}\n\nAnswer concisely and cite sources.")
    
    # Initialize Azure GPT-4o model using credentials from .env
    model = AzureChatOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        temperature=0.0  # Low temperature for deterministic answers
    )
    response = model.invoke([system_msg, human_msg])
    return response.content


# ============================
# 🪞 Reflection Step
# ============================

# Checks how relevant the generated answer is to the original question.
# It computes cosine similarity between embeddings of question, answer, and docs.
def reflect(question: str, answer: str, retrieved_docs: List[Document], embedder: SbertEmbedder) -> Dict:
    q_emb = np.array(embedder.embed_query(question))
    a_emb = np.array(embedder.embed_query(answer))

    # Cosine similarity function between two vectors
    def cos(u, v):
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u)*np.linalg.norm(v)!=0 else 0.0

    # Calculate similarity scores
    ans_score = cos(q_emb, a_emb)
    doc_scores = [cos(q_emb, np.array(embedder.embed_query(d.page_content))) for d in retrieved_docs]

    # Decide verdict based on similarity thresholds
    verdict = "relevant" if ans_score >= 0.15 else "not_relevant"
    if doc_scores and ans_score < 0.8 * max(doc_scores):
        verdict = "maybe_incomplete"

    return {
        "verdict": verdict,
        "answer_similarity": ans_score,
        "top_doc_similarity": max(doc_scores) if doc_scores else 0.0
    }


# ============================
# 🖥️ Streamlit Web App UI
# ============================

# Set up the page title, favicon, and layout
st.set_page_config(page_title="Azure RAG Agent", page_icon="⚡", layout="wide")
st.title("⚡ RAG Q&A Agent — Azure GPT-4o + Chroma + LangChain")
st.caption("Retrieval-Augmented Generation Agent with Reflection")

# Sidebar configuration: lets user adjust settings
st.sidebar.header("⚙️ Settings")
data_dir = st.sidebar.text_input("📂 Data Directory", "./data")
persist_dir = st.sidebar.text_input("💾 Chroma DB Directory", "./chroma_db")
chunk_size = st.sidebar.slider("🔹 Chunk Size (characters)", 500, 2000, 1000, step=100)
top_k = st.sidebar.slider("📄 Top-K docs to retrieve", 1, 10, 3)

# Clear cache button — deletes existing Chroma DB to rebuild from scratch
st.sidebar.markdown("---")
if st.sidebar.button("🧹 Clear Chroma Cache"):
    import shutil
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        st.sidebar.success("✅ Cache cleared!")


# ----------------------------
# Main app interface
# ----------------------------
st.markdown("### 💬 Ask a Question")
question = st.text_area("Enter your question here:", placeholder="e.g. What are the benefits of renewable energy?")


# ============================
# 🚀 Run the RAG Agent
# ============================
if st.button("🚀 Run RAG Agent"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Running RAG agent..."):
            start = time.time()
            embedder = SbertEmbedder()  # Initialize embedding model
            docs = ingest_documents(data_dir, chunk_size)  # Load and chunk documents
            if not docs:
                st.error("No documents found in data directory.")
                st.stop()
            vectordb = build_chroma(docs, persist_dir, embedder)  # Build or load Chroma DB
            results = vectordb.similarity_search(question, k=top_k)  # Retrieve top-K similar docs
            answer = generate_answer(question, results)  # Generate answer from Azure GPT
            reflection = reflect(question, answer, results, embedder)  # Evaluate answer relevance
            elapsed = time.time() - start

        # Display results
        st.success(f"✅ Completed in {elapsed:.2f}s")
        st.subheader("🧩 Final Answer")
        st.write(answer)

        st.subheader("📂 Retrieved Sources")
        for d in results:
            st.markdown(f"- `{d.metadata['source']}`")

        st.subheader("🪞 Reflection")
        st.json(reflection)

st.markdown("---")
st.caption("© 2025 — LangChain RAG Agent Demo (Interview Task 1)")
