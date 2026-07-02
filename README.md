<div align="center">

# 🏏 Secure Cricket RAG Intelligence Engine

### End-to-End Retrieval-Augmented Generation Pipeline with Fully Homomorphic Encryption

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-Framework-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-FF6F00?style=for-the-badge)](https://trychroma.com)
[![TenSEAL](https://img.shields.io/badge/TenSEAL-CKKS_FHE-8B5CF6?style=for-the-badge)](https://github.com/OpenMined/TenSEAL)

---

*A production-ready, locally hosted RAG chatbot that answers cricket questions using Wikipedia data, with document re-ranking secured by Fully Homomorphic Encryption (FHE).*

**Bharti Airtel — Summer Internship 2026 | IIITDM Kurnool**

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Screenshots](#-screenshots)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Part 1 — Core Pipeline](#-part-1--core-pipeline)
- [Part 2 — Optimised Pipeline](#-part-2--optimised-pipeline)
- [FHE Security Layer](#-fhe-security-layer)
- [Performance](#-performance)
- [Documentation](#-documentation)
- [License](#-license)

---

## 🔍 Overview

This project implements a **Secure Cricket RAG Intelligence Engine** — a domain-specific chatbot that:

1. **Ingests** Wikipedia articles on cricket (rules, players, tournaments, formats)
2. **Chunks & embeds** the text using `nomic-embed-text` via Ollama
3. **Stores** embeddings in a ChromaDB vector database with HNSW indexing
4. **Retrieves** semantically relevant chunks at query time
5. **Re-ranks** candidates using **CKKS Fully Homomorphic Encryption** (blind dot products — vectors never exposed)
6. **Generates** grounded answers using **Llama 3.1 / 3.2** with strict anti-hallucination prompting

> 🔐 **Key Innovation:** The FHE re-ranking layer ensures that document and query vectors are never exposed in plaintext during similarity scoring. The server computes cosine similarity on encrypted ciphertexts and only decrypts the final scalar scores.

---

## 🏗 Architecture

```
┌─────────────┐     ┌──────────────┐     ┌───────────────┐
│ Wikipedia    │────▶│ Chunk & Embed│────▶│   ChromaDB    │
│ .txt Files   │     │ nomic-embed  │     │  HNSW Index   │
└─────────────┘     └──────────────┘     └───────┬───────┘
                                                  │
┌─────────────┐     ┌──────────────┐              │
│ User Query  │────▶│ Query Embed  │──────────────┤
│ (Streamlit)  │     │ nomic-embed  │              │
└─────────────┘     └──────┬───────┘              │
                           │                       │
                    ┌──────▼───────────────────────▼──┐
                    │    🔒 FHE Security Layer         │
                    │  ┌────────┐  ┌──────┐  ┌──────┐ │
                    │  │CKKS    │─▶│Blind │─▶│Decrypt│ │
                    │  │Encrypt │  │ Dot  │  │& Rank │ │
                    │  └────────┘  └──────┘  └──────┘ │
                    └──────────────────┬──────────────┘
                                       │
                    ┌──────────────────▼──────────────┐
                    │  Llama 3.1/3.2 via Ollama       │
                    │  Anti-Hallucination Prompt       │
                    │  ──▶ Streamed Answer             │
                    └─────────────────────────────────┘
```

---

## 📸 Screenshots

### Part 1 — Core Pipeline UI
<div align="center">
<img src="docs/screenshots/screenshot_part1.png" alt="Core Pipeline UI" width="700"/>
<p><em>Basic Streamlit chat interface with FHE-secured retrieval</em></p>
</div>

### Part 2 — Optimised Pipeline UI
<div align="center">
<img src="docs/screenshots/screenshot_part2_welcome.png" alt="Optimised UI Welcome" width="700"/>
<p><em>Premium dark glassmorphic theme with sidebar dashboard and system status</em></p>
</div>

<div align="center">
<img src="docs/screenshots/screenshot_part2_query.png" alt="Optimised UI Query" width="700"/>
<p><em>Query response with FHE timing metrics, source attribution, and streaming</em></p>
</div>

---

## 📂 Project Structure

```
Airtel-Internship/
│
├── part1-core-pipeline/              # 🏏 Part 1 — Core RAG + FHE
│   ├── database_creation.py          # Basic data ingestion (batch 100)
│   ├── cricket_context.py            # Wikipedia scraper (rules & glossary)
│   ├── database_extension.py         # Wikipedia scraper (players & tournaments)
│   ├── cric_chat.py                  # CLI chatbot with chat history
│   └── ui1.py                        # Streamlit UI with FHE re-ranking
│
├── part2-optimised-pipeline/         # ⚡ Part 2 — Optimised & Premium
│   ├── cricket_bot.py                # Optimised ingestion (HNSW, batch 500, multithreaded)
│   ├── app.py                        # Premium dark UI with full feature set
│   └── .streamlit/
│       └── config.toml               # Dark theme configuration
│
├── docs/
│   ├── Cricket_chatbot_project.pdf   # 📄 Complete technical report (23 pages)
│   └── screenshots/
│       ├── screenshot_part1.png
│       ├── screenshot_part2_welcome.png
│       └── screenshot_part2_query.png
│
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Ignore embeddings, cache, env files
└── README.md                         # This file
```

---

## ⚙️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM Engine** | Ollama (local) | Serve open-source LLMs without cloud APIs |
| **Generation** | Llama 3.1 / 3.2 (3B) | Answer generation with factual grounding |
| **Embeddings** | nomic-embed-text | 768-dim dense vectors for semantic search |
| **Vector DB** | ChromaDB | Persistent HNSW index with cosine similarity |
| **Orchestration** | LangChain | Document loaders, splitters, prompt templates |
| **Security** | TenSEAL (CKKS) | Fully Homomorphic Encryption for blind re-ranking |
| **Frontend** | Streamlit | Chat-based web interface |
| **Data Source** | Wikipedia API | Cricket articles (rules, players, tournaments) |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

### 1. Clone the Repository

```bash
git clone https://github.com/vikramzw-max/Airtel-Internship.git
cd Airtel-Internship
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull Ollama Models

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 4. Run the Pipeline

```bash
# Build the vector database (one-time)
cd part2-optimised-pipeline
python cricket_bot.py

# Launch the chatbot
streamlit run app.py
```

---

## 🏏 Part 1 — Core Pipeline

The foundational implementation with basic RAG + FHE re-ranking.

| File | Description |
|------|-------------|
| `database_creation.py` | Loads `.txt` files, chunks at 1000 chars, embeds with nomic-embed-text, stores in ChromaDB |
| `cricket_context.py` | Scrapes 10 Wikipedia pages (Laws, Glossary, Batting, Bowling, etc.) and appends to the database |
| `database_extension.py` | Extends the database with player pages (Kohli, Dhoni, Rohit) and tournament data (IPL, World Cup) |
| `cric_chat.py` | CLI chatbot with MMR retrieval, contextual question reformulation, and chat memory |
| `ui1.py` | Streamlit web UI with CKKS FHE re-ranking, cached embeddings, and streaming responses |

### Key Features
- ✅ CKKS FHE encrypted document re-ranking
- ✅ Chat history with conversational memory
- ✅ Anti-hallucination prompt (context-only answers)
- ✅ Streaming LLM responses

---

## ⚡ Part 2 — Optimised Pipeline

Major performance and UI overhaul over Part 1.

| Improvement | Part 1 | Part 2 |
|-------------|--------|--------|
| File loading | Sequential | **Multithreaded** |
| Batch size | 100 | **500** |
| Index type | Default (L2) | **HNSW Cosine** |
| HNSW build EF | 100 | **200** |
| HNSW connections (M) | 16 | **24** |
| Embedding retrieval | Re-computed per query | **Fetched from index** |
| UI theme | Basic white | **Dark glassmorphic** |
| Query enhancement | None | **Cricket synonym expansion** |
| Anti-hallucination | Basic prompt | **Strict rules + self-check** |

### Key Features
- ⚡ **50–80% faster** response times (eliminated redundant embedding)
- 🎨 Premium dark UI with glassmorphism, animations, and Inter typography
- 🏏 Cricket-specific query reformulation (40+ synonym mappings)
- 📊 Configurable pipeline parameters via sidebar sliders
- 📄 Source attribution with expandable document viewer
- ⏱️ Performance metrics (total time, FHE time, source count)

---

## 🔒 FHE Security Layer

The re-ranking stage uses the **CKKS** (Cheon-Kim-Kim-Song) Fully Homomorphic Encryption scheme:

```python
# CKKS context — 128-bit security, single multiplicative depth
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 60],  # 160 bits / 3 RNS limbs
)
context.generate_galois_keys()
context.global_scale = 2**40
```

**How it works:**
1. L2-normalize query and document vectors (so dot product = cosine similarity)
2. Encrypt both vectors as CKKS ciphertexts
3. Compute `encrypted_query.dot(encrypted_doc)` — math happens on ciphertext
4. Decrypt only the scalar similarity score
5. Rank and select top-k documents

**Security guarantees:**
- 🔐 128-bit security level
- 🔑 All keys generated and stored locally
- 🚫 Raw vectors never exposed during scoring
- ✅ Only scalar scores are decrypted

---

## 📊 Performance

| Stage | Core (v1) | Optimised (v2) | Improvement |
|-------|-----------|----------------|-------------|
| Query embedding | 0.1–0.3s | 0.1–0.3s | — |
| ChromaDB retrieval | 0.05s | 0.05s | — |
| Document re-embedding | **10–20s** | **0s** | ✅ Eliminated |
| FHE encrypt + dot product | 0.5–0.8s | 0.5–0.8s | — |
| LLM generation | 5–15s | 5–15s | Streamed |
| **Total** | **17–35s** | **6–16s** | **50–80% faster** |

> The largest gain came from eliminating redundant document re-embedding. V1 called `embed_documents()` on retrieved chunks every query. V2 fetches pre-stored embeddings directly via `collection.query(include=["embeddings"])`.

---

## 📄 Documentation

The complete technical report is available at [`docs/Cricket_chatbot_project.pdf`](docs/Cricket_chatbot_project.pdf) (23 pages), covering:

- System architecture and design decisions
- Data ingestion pipeline (v1 and v2)
- CKKS parameter rationale and security analysis
- FHE re-ranking mathematics
- Anti-hallucination prompt engineering
- Performance benchmarks and optimization
- Deployment guide (local + Google Colab)

---

## 👤 Author

**Vikram**
- Institution: IIITDM Kurnool
- Organization: Bharti Airtel — Summer Internship 2026
- GitHub: [@vikramzw-max](https://github.com/vikramzw-max)

---

## 📝 License

This project was developed as part of the Bharti Airtel Summer Internship Program 2026.

---

<div align="center">

**Built with 🏏 and 🔐 at Airtel**

</div>
