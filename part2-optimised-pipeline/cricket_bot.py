import time
import os
import sys
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIGURATION — Edit these paths as needed
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CRICKET_DATA_DIR = r"C:\Users\vikra\Videos\airtel_internship\RAG\cricket_data"
PERSIST_DIR      = "cricket_embeddings_v2"  # ← New folder for updated embeddings
CHUNK_SIZE       = 1000
CHUNK_OVERLAP    = 200
BATCH_SIZE       = 500          # ↑ from 100 → faster ingestion
EMBEDDING_MODEL  = "nomic-embed-text"
# ChromaDB HNSW index settings for optimal cosine retrieval
HNSW_CONFIG = {
    "hnsw:space": "cosine",             # Cosine similarity (not L2)
    "hnsw:construction_ef": 200,        # Higher = better index quality
    "hnsw:M": 24,                       # More connections = better recall
    "hnsw:search_ef": 150,              # Query-time recall/speed balance
}
def main():
    print("=" * 60)
    print("  🏏  CRICKET RAG — DATA INGESTION PIPELINE")
    print("=" * 60)
    # ── Validate data directory ──────────────────────────────
    if not os.path.exists(CRICKET_DATA_DIR):
        print(f"\n  ❌ Data directory not found:\n     {CRICKET_DATA_DIR}")
        print("     Please update CRICKET_DATA_DIR in this script.")
        sys.exit(1)
    txt_files = [f for f in os.listdir(CRICKET_DATA_DIR) if f.endswith(".txt")]
    print(f"\n  📁 Data Directory  : {CRICKET_DATA_DIR}")
    print(f"  📄 Text Files Found: {len(txt_files)}")
    if len(txt_files) == 0:
        print("\n  ❌ No .txt files found in the data directory.")
        sys.exit(1)
    # ── Step 1: Load Documents ───────────────────────────────
    print(f"\n{'─' * 50}")
    print("  📥 Step 1/4 — Loading Documents...")
    t0 = time.time()
    loader = DirectoryLoader(
        CRICKET_DATA_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
        use_multithreading=True,     # ← Parallel file I/O
    )
    try:
        docs = loader.load()
    except Exception as e:
        print(f"\n  ❌ Failed to load documents: {e}")
        sys.exit(1)
    load_time = time.time() - t0
    print(f"  ✅ Loaded {len(docs)} documents in {load_time:.1f}s")
    # ── Step 2: Split into Chunks ────────────────────────────
    print(f"\n{'─' * 50}")
    print(f"  ✂️  Step 2/4 — Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    t0 = time.time()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    split_time = time.time() - t0
    # Enrich metadata on each chunk
    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        chunk.metadata["filename"] = os.path.basename(source)
        chunk.metadata["char_count"] = len(chunk.page_content)
    print(f"  ✅ Created {len(chunks)} chunks in {split_time:.1f}s")
    avg_chars = sum(c.metadata["char_count"] for c in chunks) / max(len(chunks), 1)
    print(f"     Average chunk size: {avg_chars:.0f} characters")
    # ── Step 3: Initialize Embeddings ────────────────────────
    print(f"\n{'─' * 50}")
    print(f"  🧠 Step 3/4 — Connecting to Ollama ({EMBEDDING_MODEL})...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    try:
        test_vec = embeddings.embed_query("cricket test connection")
        embed_dim = len(test_vec)
        print(f"  ✅ Embedding model ready — dimension: {embed_dim}")
    except Exception as e:
        print(f"\n  ❌ Cannot connect to Ollama: {e}")
        print("  ╭──────────────────────────────────────────────╮")
        print("  │  Make sure Ollama is running:                │")
        print("  │    1. Start Ollama:  ollama serve            │")
        print("  │    2. Pull model:    ollama pull nomic-embed-text │")
        print("  ╰──────────────────────────────────────────────╯")
        sys.exit(1)
    # Create vectorstore with optimized HNSW settings
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_metadata=HNSW_CONFIG,
    )
    # ── Step 4: Batch Ingest ─────────────────────────────────
    print(f"\n{'─' * 50}")
    print(f"  💾 Step 4/4 — Ingesting {len(chunks)} chunks (batch_size={BATCH_SIZE})...")
    t0 = time.time()
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    failed_batches = 0
    for i in range(0, len(chunks), BATCH_SIZE):
        batch_num = i // BATCH_SIZE + 1
        batch = chunks[i : i + BATCH_SIZE]
        try:
            vectorstore.add_documents(batch)
        except Exception as e:
            failed_batches += 1
            print(f"\n  ⚠️  Batch {batch_num}/{total_batches} failed: {e}")
            continue
        progress = min(100, int((i + len(batch)) / len(chunks) * 100))
        bar = "█" * (progress // 2) + "░" * (50 - progress // 2)
        print(f"\r  [{bar}] {progress:>3}%  Batch {batch_num}/{total_batches}", end="", flush=True)
        time.sleep(0.2)  # Brief pause to avoid overwhelming Ollama
    ingest_time = time.time() - t0
    print()  # newline after progress bar
    if failed_batches:
        print(f"  ⚠️  {failed_batches}/{total_batches} batches failed")
    print(f"  ✅ Ingestion complete in {ingest_time:.1f}s")
    # ── Summary ──────────────────────────────────────────────
    total_time = load_time + split_time + ingest_time
    print(f"\n{'═' * 60}")
    print(f"  ✅  INGESTION COMPLETE")
    print(f"{'═' * 60}")
    print(f"  📄 Source Files : {len(txt_files)}")
    print(f"  📑 Documents   : {len(docs)}")
    print(f"  🧩 Chunks      : {len(chunks)}")
    print(f"  📐 Embed Dim   : {embed_dim}")
    print(f"  💾 Storage     : {os.path.abspath(PERSIST_DIR)}")
    print(f"  ⏱️  Total Time  : {total_time:.1f}s")
    if failed_batches:
        print(f"  ⚠️  Failures    : {failed_batches} batches")
    print(f"{'═' * 60}")
    print(f"\n  Next step: Run the chatbot with:")
    print(f"    streamlit run app.py\n")
if __name__ == "__main__":
    main()