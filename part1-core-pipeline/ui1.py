import os
import numpy as np
import streamlit as st
import tenseal as ts
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate

# ==========================================
# 1. UI CONFIGURATION
# ==========================================
st.set_page_config(page_title="Secure Cricket Bot", page_icon="🏏", layout="wide")
st.title("🏏 Secure Cricket RAG Intelligence")
st.caption("Protected by TenSEAL CKKS Fully Homomorphic Encryption (FHE)")

LLM_MODEL = "llama3.1"
EMBED_MODEL = "nomic-embed-text"
CANDIDATE_K = 8        # chunks pulled from Chroma before FHE re-ranking (was 10)
TOP_K = 4               # chunks kept after re-ranking, fed to the LLM
LLM_TEMPERATURE = 0.1   # low = more deterministic/factual answers

# ==========================================
# 2. BACKEND & ENCRYPTION INITIALIZATION
# ==========================================
@st.cache_resource(show_spinner=False)
def initialize_fhe():
    """
    Sets up the CKKS context.
    A dot product only needs ONE multiplicative level (multiply, then a
    level-preserving rotate-and-sum). The original [60,40,40,60] chain
    (200 bits / 4 RNS limbs) was provisioned for two multiplications.
    Dropping to [60,40,60] (160 bits / 3 limbs) cuts the per-ciphertext
    work by ~25% with no change in security margin: poly_modulus_degree=8192
    is rated for ~218 bits at the 128-bit security level, so 160 bits is
    still comfortably within spec.
    """
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 60],
    )
    context.generate_galois_keys()  # needed for the rotate-sum inside .dot()
    context.global_scale = 2**40
    return context


@st.cache_resource(show_spinner=False)
def initialize_rag():
    """Loads the database and LLM model. Works for Colab & Local environments."""
    if os.path.exists("/content/cricket_embeddings_v2"):
        db_path = "/content/cricket_embeddings_v2"
    else:
        db_path = "./cricket_embeddings_v2"

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    if not os.path.exists(db_path):
        return None, embeddings, None

    vectorstore = Chroma(persist_directory=db_path, embedding_function=embeddings)
    llm = OllamaLLM(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
    return vectorstore, embeddings, llm


fhe_context = initialize_fhe()
vectorstore, embeddings_engine, llm = initialize_rag()

if not vectorstore:
    st.error("Database not found! Please run your database building script first to generate the `cricket_embeddings_v2` folder.")
    st.stop()

STRICT_PROMPT = """
You are a highly accurate cricket chatbot.
You use the provided Context to answer factual cricket questions, and the Chat History to remember the conversation.

CRITICAL INSTRUCTION:
1. If the user asks a factual cricket question, use ONLY the Context. If it's not in the context, reply exactly: "I could not find the answer in the document".
2. If the user asks about the conversation itself (like "what did I just ask?"), answer using the Chat History.

Chat History:
{chat_history}

Context:
{context}

Question: {question}
Answer:"""

prompt_template = PromptTemplate(
    template=STRICT_PROMPT, input_variables=["context", "chat_history", "question"]
)

# ==========================================
# 3. HELPERS
# ==========================================
@st.cache_data(show_spinner=False, max_entries=200)
def embed_query_cached(text: str):
    """Avoids re-calling Ollama for a question that's already been asked this session."""
    return embeddings_engine.embed_query(text)


def normalize(vec):
    """L2-normalize so the homomorphic dot product approximates cosine
    similarity instead of being skewed by raw embedding magnitude — this
    is what actually determines re-ranking *accuracy*, not just speed."""
    arr = np.array(vec, dtype=np.float64)
    norm = np.linalg.norm(arr)
    if norm == 0:
        return arr.tolist()
    return (arr / norm).tolist()


def fetch_candidates(query_vector, query_text, k):
    """
    Pulls the top-k chunks AND their already-computed embeddings straight
    from Chroma in a single round trip.

    The original code called retriever.invoke() (which embeds + searches
    internally) and then called embeddings_engine.embed_documents() AGAIN
    on the same text — a second, redundant Ollama embedding pass on every
    single query. That redundant pass, not the FHE math, was almost
    certainly the dominant source of latency. Chroma already stored these
    vectors at index time, so we just ask for them back.
    """
    try:
        raw = vectorstore._collection.query(
            query_embeddings=[query_vector],
            n_results=k,
            include=["documents", "embeddings", "metadatas"],
        )
        docs = raw["documents"][0]
        vecs = [
            v.tolist() if isinstance(v, np.ndarray) else list(v)
            for v in raw["embeddings"][0]
        ]
        return docs, vecs
    except Exception:
        # Fallback if a future chromadb/langchain version changes the
        # private collection API — slower, but keeps the app working.
        retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        docs = [d.page_content for d in retriever.invoke(query_text)]
        vecs = embeddings_engine.embed_documents(docs)
        return docs, vecs


# ==========================================
# 4. CHAT INTERFACE & LOGIC
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_query := st.chat_input("Ask a cricket question securely..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        error = None
        final_context = ""

        with st.status("🔒 Securing & retrieving context...", expanded=True) as status:
            try:
                st.write("1. Retrieving context + embeddings from Vector DB...")
                query_vector = embed_query_cached(user_query)
                doc_texts, doc_vectors = fetch_candidates(
                    query_vector, user_query, CANDIDATE_K
                )

                st.write("2. Encrypting query & documents (CKKS FHE)...")
                encrypted_query = ts.ckks_vector(fhe_context, normalize(query_vector))

                st.write("3. Performing blind vector scoring (re-ranking)...")
                secure_scores = []
                for i, doc_vec in enumerate(doc_vectors):
                    enc_doc = ts.ckks_vector(fhe_context, normalize(doc_vec))
                    secure_scores.append((i, encrypted_query.dot(enc_doc)))

                st.write(f"4. Decrypting & selecting top {TOP_K} matches...")
                decrypted_scores = [(i, s.decrypt()[0]) for i, s in secure_scores]
                decrypted_scores.sort(key=lambda x: x[1], reverse=True)
                top_indices = [i for i, _ in decrypted_scores[:TOP_K]]
                final_context = "\n\n".join(doc_texts[i] for i in top_indices)

                status.update(label="✅ Context secured", state="complete", expanded=False)
            except Exception as e:
                error = e
                status.update(label="❌ Error during secure processing", state="error", expanded=True)

        if error:
            response = f"An error occurred during secure processing: {error}"
            st.markdown(response)
        else:
            history_list = []
            for msg in st.session_state.messages[-6:]:
                role = "User" if msg["role"] == "user" else "AI"
                history_list.append(f"{role}: {msg['content']}")
            history_str = "\n".join(history_list)

            formatted_prompt = prompt_template.format(
                context=final_context,
                chat_history=history_str,
                question=user_query,
            )
            # Stream tokens as they're generated instead of waiting for the
            # full completion — this is the biggest perceived-speed win on
            # the generation side, independent of the FHE/retrieval work above.
            response = st.write_stream(llm.stream(formatted_prompt))

        st.session_state.messages.append({"role": "assistant", "content": response})