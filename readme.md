# ⚡ Azure RAG Q&A Agent using LangChain, Chroma, and Streamlit

## 🧩 Overview  
This project implements a **Retrieval-Augmented Generation (RAG)** AI Agent using **Azure OpenAI (GPT-4o)**, **LangChain**, and **ChromaDB**.  
It can answer user questions based on a local text knowledge base (`.txt` / `.pdf`) using a LangGraph-style pipeline with four stages:  
**Plan → Retrieve → Answer → Reflect**

The agent runs locally and includes a **Streamlit web interface** for interactive queries.

---

## 🎯 Objectives  

- Demonstrate understanding of **RAG (Retrieval-Augmented Generation)**.  
- Show modular AI agent workflow using **LangChain + Azure OpenAI**.  
- Implement **reflection logic** for answer relevance.  
- Provide a simple **Streamlit UI** for end-user interaction.

---

## 🛠️ Architecture  

### 🔹 Agent Workflow  

| Node | Description |
|------|--------------|
| **Plan** | Interprets user question and decides if retrieval is needed. |
| **Retrieve** | Fetches relevant context from local files using **ChromaDB**. |
| **Answer** | Generates a response using **Azure GPT-4o** and retrieved context. |
| **Reflect** | Evaluates the relevance and completeness of the answer. |

---

### 🔹 Tech Stack  

| Component | Technology |
|------------|-------------|
| **LLM** | Azure OpenAI GPT-4o |
| **Vector Store** | ChromaDB |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) |
| **Framework** | LangChain (v0.3+), LangChain-OpenAI, LangChain-Chroma |
| **UI** | Streamlit |
| **Language** | Python 3.10 + |

---

## 📁 Folder Structure  

```bash
Rag_Agent/
│
├── data/                             # Knowledge base documents used for retrieval
│   ├── renewable_energy.txt           # Example dataset about renewable energy
│   ├── solar_energy.txt               # (optional) additional domain files
│   └── wind_energy.txt                # (optional) additional domain files
│
├── chroma_db/                         # Auto-generated local Chroma vector database
│   └── index/                         # Stores document embeddings and metadata
│
├── rag_agent.py                       # Core backend logic implementing RAG pipeline
│                                       # Handles document ingestion, embeddings,
│                                       # retrieval (Chroma), Azure GPT-4o generation,
│                                       # and reflection analysis
│
├── rag_ui.py                          # Streamlit frontend for interactive question answering
│                                       # Connects with rag_agent.py and displays results
│
├── requirements.txt                   # Python dependencies list for reproducibility
│
├── .env                               # Azure 
│                                       # Example:
│                                       # AZURE_OPENAI_API_KEY=your_key
│                                       # AZURE_OPENAI_ENDPOINT=https://your-endpoint.cognitiveservices.azure.com
│                                       # AZURE_OPENAI_DEPLOYMENT=gpt-4o
│                                       # AZURE_OPENAI_API_VERSION=2024-08-01-preview
│
├── README.md                          # Project documentation file

```

---

## ⚙️ Setup & Installation

### 1️⃣ Create Environment
```bash
python -m venv .venv
.venv\Scripts\activate   # on Windows
source .venv/bin/activate  # on Linux/Mac
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Configure Azure Credentials
Create a `.env` file in the root directory:
```
AZURE_OPENAI_API_KEY=your_azure_openai_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource-name.cognitiveservices.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-08-01-preview
```


---

## 🚀 Running the Application

### ▶️ Launch the Streamlit Interface
```bash
streamlit run rag_ui.py
```
Then open your browser at:
```
http://localhost:8501
```

---

## 💬 Usage Instructions
1. Place `.txt` or `.pdf` files inside the `data/` folder.  
2. Enter your question in the Streamlit app text box.  
3. The agent will:
   - Retrieve relevant context from your documents
   - Generate an answer using Azure GPT-4o
   - Reflect on the relevance of the answer

4. You’ll see:
   - ✅ Final Answer
   - 📂 Retrieved Sources
   - 🪞 Reflection Verdict

---

## 🧠 Example Interaction
**Question:**
> What are the benefits of renewable energy?

**Answer:**
> Renewable energy reduces greenhouse gas emissions and decreases dependence on fossil fuels [data/renewable_energy.txt].

**Reflection:**
> Verdict: Relevant  
> Cosine Similarity: 0.68

---

## 📊 Key Features

✅ Azure GPT-4o Integration  
✅ ChromaDB for Fast Vector Retrieval  
✅ Sentence-Transformer Embeddings (offline)  
✅ Reflection-based Relevance Checking  
✅ Streamlit Web UI  
✅ Modular, Extensible RAG Pipeline  

---

## 💡 Future Enhancements
- Add automatic query logging (`query_logs.jsonl`) for future evaluation.
- Integrate RAGAS for quantitative scoring.
- Enable PDF uploads and summarization through Streamlit.
- Use LangSmith or TruLens for trace visualization.

---

## 👤 Author
**Name:** Yash Nema 
**Project:** Interview Task 1 — AI Agent (LangGraph-style RAG)  
**Date:** November 2025  

---

## 📜 License
All rights reserved © 2025 — Ash Nicolus.

