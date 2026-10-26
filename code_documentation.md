# ⚡ Azure RAG Q&A Agent — Detailed Documentation

## 🧠 Project Overview
This document explains the inner workings of the **Azure RAG Q&A Agent**, a Retrieval-Augmented Generation (RAG) pipeline powered by **Azure OpenAI GPT-4o**, **LangChain**, and **ChromaDB** with an interactive **Streamlit UI**.

The system allows users to ask questions based on locally stored knowledge files (`.txt` or `.pdf`), retrieves the most relevant context using semantic similarity, and generates context-aware answers — all while validating the relevance of responses.

---

## 🧩 High-Level Workflow

```
User Question
   ↓
[Ingest] → Load & chunk documents
   ↓
[Embed] → Convert text chunks to embeddings
   ↓
[Store] → Save embeddings in Chroma vector DB
   ↓
[Retrieve] → Retrieve top-k relevant document chunks
   ↓
[Answer] → Use Azure GPT-4o to generate contextual answer
   ↓
[Reflect] → Evaluate answer relevance via similarity scoring
```

---

## 🧱 Key Components

### 1️⃣ Imports and Setup
The script uses `Streamlit` for UI, `SentenceTransformer` for local embeddings, `Chroma` for vector storage, and `AzureChatOpenAI` for generating answers.
```python
import streamlit as st
import os, time
from dotenv import load_dotenv
from pathlib import Path
from typing import List, Dict

from sentence_transformers import SentenceTransformer
import numpy as np
import PyPDF2

from langchain_chroma import Chroma
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.docstore.document import Document
```

### 2️⃣ Environment Setup
```python
load_dotenv()
```
Loads the Azure credentials stored in `.env`:
```
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_ENDPOINT=https://your-resource.cognitiveservices.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-08-01-preview
```

---

## 📚 Document Loading Functions

### Load Text Files
```python
def load_text_file(path: Path) -> str:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()
```
### Load PDF Files
```python
def load_pdf_file(path: Path) -> str:
    text = []
    with open(path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text.append(page.extract_text() or '')
    return '\n'.join(text)
```
These extract plain text from `.txt` or `.pdf` documents, preparing them for embedding.

---

## 🧩 Document Ingestion
Splits large documents into smaller chunks to improve retrieval granularity.
```python
def ingest_documents(data_dir: str, chunk_size: int = 1000) -> List[Document]:
    ...
```
Each chunk is wrapped in a LangChain `Document` object with metadata (source path, chunk index).

---

## 🧬 SBERT Embedding Class
Uses **Sentence Transformers (MiniLM-L6-v2)** to convert text into embeddings.
```python
class SbertEmbedder:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
```
This model runs locally and produces 384-dimensional dense vectors for semantic comparison.

---

## 💾 Chroma Vector Store
Handles storage and retrieval of embeddings.
```python
def build_chroma(docs: List[Document], persist_dir: str, embedder: SbertEmbedder):
    ...
```
- **Creates a Chroma DB** if it doesn’t exist.
- **Loads** existing Chroma DB otherwise.
- Each document is embedded and stored with metadata for future retrieval.

---

## 💬 Answer Generation (Azure GPT-4o)
Builds a context-aware prompt using retrieved text and queries Azure OpenAI for the final answer.
```python
def generate_answer(question: str, retrieved_docs: List[Document]) -> str:
    context = '\n\n'.join([f"[{d.metadata['source']}]\n{d.page_content}" for d in retrieved_docs])
    ...
    response = model.invoke([system_msg, human_msg])
    return response.content
```
**Logic:**
1. Formats all retrieved document chunks as a `context`.
2. Sends a structured prompt (system + human message) to GPT-4o.
3. Returns a concise, source-cited answer.

---

## 🪞 Reflection Logic
Evaluates how relevant the answer is compared to the question.
```python
def reflect(question: str, answer: str, retrieved_docs: List[Document], embedder: SbertEmbedder) -> Dict:
    ...
```
### How it works:
- Embeds the **question** and **answer** using SBERT.
- Computes cosine similarity between question ↔ answer and question ↔ docs.
- Returns a verdict:
  - `relevant` → good match
  - `maybe_incomplete` → partial overlap
  - `not_relevant` → weak match

---

## 🖥️ Streamlit Application
Sets up the user interface for interaction.
```python
st.set_page_config(page_title='Azure RAG Agent', page_icon='⚡', layout='wide')
st.title('⚡ RAG Q&A Agent — Azure GPT-4o + Chroma + LangChain')
```
### Sidebar Configuration:
- Data directory selector (`data/` by default)
- Chroma DB path
- Chunk size slider (500–2000 chars)
- Top-k retrieval count
- Cache clear button to delete existing DB

### Main Panel:
- Input box for user question.
- Run button → executes full pipeline:
  1. Ingest → Retrieve → Generate → Reflect.
- Displays results:
  - ✅ Final Answer
  - 📂 Retrieved Sources
  - 🪞 Reflection verdict (relevant / incomplete / not relevant)

---

## 🧠 Example Output
**Question:**  
> What are the benefits of renewable energy?

**Answer:**  
> Renewable energy reduces greenhouse gas emissions and decreases dependence on fossil fuels [data/renewable_energy.txt].

**Reflection:**  
> Verdict: relevant (Cosine similarity ≈ 0.68)

---

## 📊 Key Advantages
- 💡 **Local Embeddings** → fast and private
- ⚡ **Azure GPT-4o Integration** → high-quality generation
- 💾 **ChromaDB Persistence** → instant reloads
- 🧮 **Reflection Scoring** → built-in relevance feedback
- 🖥️ **Streamlit UI** → intuitive and interactive

---

## 🧩 Usage Summary
1. Place `.txt` or `.pdf` files in the `data/` directory.  
2. Launch the app:
```bash
streamlit run rag_ui.py
```
3. Ask a question.  
4. View final answer, retrieved context, and reflection verdict directly in your browser.

---

## 🧱 Design Philosophy
This project emphasizes:
- **Explainability** — Each step (plan → retrieve → answer → reflect) is explicit.
- **Extensibility** — Easily replace Chroma with FAISS or upgrade embeddings.
- **Portability** — Runs locally; only Azure GPT requires API calls.

---

## 👤 Author
**Harsh Gupta**  
*Interview Task 1 — LangGraph-style RAG Agent*  
November 2025

