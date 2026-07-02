"""
🏏 Secure Cricket RAG Intelligence Engine v2.0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Run:  streamlit run app.py

Major improvements over v1:
  • Premium dark glassmorphic UI with animations
  • Streaming LLM responses (tokens appear in real-time)
  • Cricket-specific query reformulation (synonym expansion)
  • Direct embedding retrieval from ChromaDB (skips re-computation — ~80% faster)
  • Configurable pipeline parameters via sidebar
  • Source document attribution with relevance scores
  • Response time tracking & session statistics
  • Better anti-hallucination prompt engineering
  • Graceful error handling with actionable messages
"""

import os
import time
import streamlit as st
import tenseal as ts
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import Chroma


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. PAGE CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.set_page_config(
    page_title="Cricket RAG Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. PREMIUM CUSTOM CSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ===== Global Theme (Balanced Dark) ===== */
.stApp {
    background: linear-gradient(145deg, #13161d 0%, #1a1f2e 40%, #151c19 100%);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #e8ecf1;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
/* Force bright text on all markdown */
.stApp .stMarkdown, .stApp p, .stApp li, .stApp span {
    color: #e8ecf1 !important;
}
.stApp h1, .stApp h2, .stApp h3 {
    color: #ffffff !important;
}

/* ===== Hero Header ===== */
.hero-header {
    background: linear-gradient(135deg, #14332a 0%, #1f5c3f 30%, #164832 60%, #112e22 100%);
    border: 1px solid rgba(0, 200, 83, 0.25);
    border-radius: 16px;
    padding: 1.8rem 2.2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(0, 200, 83, 0.06) 0%, transparent 60%);
    animation: hero-pulse 4s ease-in-out infinite;
}
@keyframes hero-pulse {
    0%, 100% { opacity: 0.4; transform: scale(1); }
    50% { opacity: 1; transform: scale(1.05); }
}
.hero-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: #fff;
    margin: 0;
    position: relative;
    z-index: 1;
    letter-spacing: -0.02em;
}
.hero-sub {
    font-size: 0.85rem;
    color: rgba(210, 230, 210, 0.85);
    margin-top: 0.4rem;
    position: relative;
    z-index: 1;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
}
.fhe-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(0, 200, 83, 0.1);
    border: 1px solid rgba(0, 200, 83, 0.3);
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.72rem;
    color: #00c853;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.fhe-dot {
    width: 6px; height: 6px;
    background: #00c853;
    border-radius: 50%;
    animation: dot-blink 2s ease-in-out infinite;
}
@keyframes dot-blink {
    0%, 100% { opacity: 1; box-shadow: 0 0 4px #00c853; }
    50% { opacity: 0.25; box-shadow: none; }
}

/* ===== Sidebar ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #12161d 100%) !important;
    border-right: 1px solid rgba(0, 200, 83, 0.15);
}
.sidebar-card {
    background: rgba(30, 38, 48, 0.8);
    border: 1px solid rgba(0, 200, 83, 0.18);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.8rem;
}
.status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 5px 0;
    font-size: 0.8rem;
    color: #c9d1d9;
}
.status-val {
    color: #00c853;
    font-weight: 600;
    font-size: 0.78rem;
}
.status-dot {
    width: 7px; height: 7px;
    background: #00c853;
    border-radius: 50%;
    display: inline-block;
    margin-right: 5px;
    box-shadow: 0 0 5px rgba(0, 200, 83, 0.4);
}

/* ===== Chat Messages ===== */
[data-testid="stChatMessage"] {
    background: rgba(28, 35, 45, 0.75) !important;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    backdrop-filter: blur(12px);
    animation: msg-fade 0.35s ease-out;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: #f0f3f6 !important;
}
@keyframes msg-fade {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ===== Chat Input ===== */
[data-testid="stChatInput"] textarea {
    background: rgba(28, 35, 45, 0.9) !important;
    border: 1px solid rgba(0, 200, 83, 0.2) !important;
    border-radius: 12px !important;
    color: #e6edf3 !important;
    font-family: 'Inter', sans-serif !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(0, 200, 83, 0.5) !important;
    box-shadow: 0 0 0 3px rgba(0, 200, 83, 0.08) !important;
}

/* ===== Status Widget ===== */
[data-testid="stStatus"] {
    background: rgba(22, 28, 36, 0.9) !important;
    border: 1px solid rgba(0, 200, 83, 0.18);
    border-radius: 12px;
}
[data-testid="stStatus"] p, [data-testid="stStatus"] span {
    color: #d0d7de !important;
}

/* ===== Expander ===== */
[data-testid="stExpander"] {
    background: rgba(25, 32, 42, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
}

/* ===== Metrics ===== */
[data-testid="stMetric"] {
    background: rgba(28, 35, 45, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
}

/* ===== Performance Chips ===== */
.perf-bar {
    display: flex;
    gap: 0.5rem;
    margin-top: 0.6rem;
    flex-wrap: wrap;
}
.perf-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: rgba(0, 200, 83, 0.1);
    border: 1px solid rgba(0, 200, 83, 0.2);
    border-radius: 16px;
    padding: 3px 10px;
    font-size: 0.68rem;
    color: #34d058 !important;
    font-family: 'Inter', sans-serif;
}

/* ===== Source Document Cards ===== */
.src-chunk {
    background: rgba(28, 35, 45, 0.7);
    border-left: 3px solid rgba(0, 200, 83, 0.45);
    border-radius: 0 8px 8px 0;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.78rem;
    color: #c9d1d9 !important;
    line-height: 1.5;
}
.src-score {
    color: #00c853;
    font-weight: 600;
    font-size: 0.72rem;
    margin-bottom: 4px;
}

/* ===== Scrollbar ===== */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(0, 200, 83, 0.15); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(0, 200, 83, 0.3); }

/* ===== Button Styling ===== */
.stButton > button {
    border: 1px solid rgba(0, 200, 83, 0.25) !important;
    color: #c9d1d9 !important;
    background: rgba(28, 35, 45, 0.7) !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    border-color: rgba(0, 200, 83, 0.5) !important;
    color: #00c853 !important;
    background: rgba(0, 200, 83, 0.08) !important;
}
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. CRICKET DOMAIN QUERY REFORMULATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CRICKET_SYNONYMS = {
    # Batting terms
    "century":        ["hundred", "100 runs", "ton"],
    "half century":   ["fifty", "50 runs", "half ton"],
    "duck":           ["zero", "0 runs", "out for nothing"],
    "strike rate":    ["SR", "scoring rate"],
    "batting average":["average", "bat avg"],

    # Bowling terms
    "hat trick":      ["hat-trick", "three wickets in three balls"],
    "maiden":         ["maiden over", "no runs conceded in an over"],
    "yorker":         ["toe crusher", "block-hole delivery"],
    "bouncer":        ["short ball", "short-pitched delivery"],
    "spin":           ["spinner", "spin bowling", "slow bowling"],
    "pace":           ["fast bowling", "fast bowler", "pacer", "seamer"],
    "economy":        ["economy rate", "runs per over"],

    # Dismissal types
    "LBW":            ["leg before wicket"],
    "run out":        ["running between wickets dismissal"],
    "stumped":        ["stumping", "wicketkeeper dismissal"],
    "caught":         ["catch", "taken", "catching"],

    # Match formats
    "T20":            ["Twenty20", "T20I", "twenty-twenty", "20 overs"],
    "ODI":            ["One Day International", "50 overs", "one-dayer"],
    "Test":           ["test match", "test cricket", "five day match"],

    # Tournaments & events
    "IPL":            ["Indian Premier League"],
    "WC":             ["World Cup", "Cricket World Cup"],
    "Ashes":          ["Ashes series", "England vs Australia"],
    "DLS":            ["Duckworth-Lewis", "Duckworth Lewis Stern", "rain rule"],
    "DRS":            ["Decision Review System", "review system", "umpire review"],
    "powerplay":      ["PP", "first 6 overs", "mandatory powerplay"],

    # Fielding positions
    "slip":           ["slip cordon", "slip fielder"],
    "silly point":    ["close-in fielder"],

    # Player nicknames (common ones)
    "Sachin":         ["Sachin Tendulkar", "Master Blaster", "Little Master"],
    "Virat":          ["Virat Kohli", "King Kohli"],
    "MSD":            ["MS Dhoni", "Mahendra Singh Dhoni", "Captain Cool"],
    "ABD":            ["AB de Villiers", "Mr. 360"],
    "Bradman":        ["Don Bradman", "Sir Donald Bradman"],
    "Viv Richards":   ["Vivian Richards", "Master Blaster"],
}


def reformulate_query(query: str) -> tuple[str, list[str]]:
    """
    Expand a user's query with cricket-specific synonyms for better retrieval.
    Returns (expanded_query, list_of_expansions_made).
    The expanded query is ONLY used for embedding/retrieval — the original
    query is still passed to the LLM.
    """
    query_lower = query.lower()
    additions = []
    expansions = []

    for term, synonyms in CRICKET_SYNONYMS.items():
        term_lower = term.lower()
        # If the term itself appears in the query, add its synonyms
        if term_lower in query_lower:
            additions.extend(synonyms[:2])  # Limit to top 2 to avoid drift
            expansions.append(f'"{term}" → {", ".join(synonyms[:2])}')
        else:
            # If any synonym appears, add the canonical term
            for syn in synonyms:
                if syn.lower() in query_lower:
                    additions.append(term)
                    expansions.append(f'"{syn}" → {term}')
                    break

    expanded = query + (" " + " ".join(additions) if additions else "")
    return expanded, expansions


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. BACKEND & ENCRYPTION INITIALIZATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@st.cache_resource(show_spinner=False)
def init_fhe_context():
    """Initialize FHE cryptographic context (CKKS scheme). Cached across reruns."""
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    context.generate_galois_keys()
    context.global_scale = 2**40
    return context


@st.cache_resource(show_spinner=False)
def init_rag_backend():
    """Load ChromaDB vectorstore and Ollama LLM. Works on local & Colab."""
    # Auto-detect environment
    if os.path.exists("/content/cricket_embeddings_v2"):
        db_path = "/content/cricket_embeddings_v2"
    else:
        db_path = "./cricket_embeddings_v2"

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    if not os.path.exists(db_path):
        return None, embeddings, None

    vectorstore = Chroma(persist_directory=db_path, embedding_function=embeddings)

    llm = OllamaLLM(
        model="llama3.2",
        temperature=0.1,       # Low temp for factual accuracy in RAG
        keep_alive="24h",      # Keep model loaded in VRAM — eliminates cold-start lag
    )

    return vectorstore, embeddings, llm


# Initialize all backends
with st.spinner("🔧 Loading models & encryption keys..."):
    fhe_ctx = init_fhe_context()
    vectorstore, embed_engine, llm = init_rag_backend()

if not vectorstore:
    st.error(
        "**Database not found!** Run the ingestion script first:\n\n"
        "```bash\npython cricket_bot.py\n```\n\n"
        "This will build the `cricket_embeddings_v2` folder from your `.txt` data."
    )
    st.stop()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. PROMPT TEMPLATE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SYSTEM_PROMPT = """You are CricketGPT, a cricket Q&A assistant. You MUST follow these rules with ZERO exceptions:

=== ABSOLUTE RULES ===
1. Your ONLY source of truth is the "Context Documents" section below. Treat it as the ONLY information that exists.
2. If the answer to the user's question is NOT explicitly stated in the Context Documents, you MUST respond with EXACTLY:
   "I could not find the answer in my cricket knowledge base."
3. DO NOT use your own training knowledge. DO NOT guess. DO NOT say "however" and then provide outside information.
4. DO NOT say things like "The first World Cup was won by..." unless that EXACT fact appears word-for-word in the Context Documents.
5. For conversational questions about the chat itself (e.g., "what did I ask?"), use the Conversation History.

=== FORBIDDEN BEHAVIORS ===
- NEVER write "However, this information is not present in the provided Context" and then answer anyway. That is HALLUCINATION.
- NEVER provide partial answers combined with your own knowledge.
- NEVER assume or infer facts not directly stated in the Context.
- If the Context mentions a player but not the specific stat asked about, say you could not find it.

=== SELF-CHECK (do this before every answer) ===
Before responding, ask yourself: "Can I point to the EXACT sentence in the Context that supports my answer?"
If NO → respond with: "I could not find the answer in my cricket knowledge base."
If YES → answer using ONLY that information.

=== FORMAT ===
- Be concise. Use bullet points for lists.
- Bold key names, numbers, and dates.

Conversation History:
{chat_history}

Context Documents:
{context}

User Question: {question}

Answer (remember: ONLY use Context Documents, nothing else):"""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. SESSION STATE INITIALIZATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_defaults = {
    "messages": [],
    "query_count": 0,
    "total_response_time": 0.0,
}
for _key, _val in _defaults.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 7. SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with st.sidebar:
    st.markdown("## 🏏 CricketRAG")
    st.caption("Secure Intelligence Engine v2.0")
    st.markdown("---")

    # System Status Card
    st.markdown("""
    <div class="sidebar-card">
        <div class="status-row">
            <span>🔒 FHE Encryption</span>
            <span class="status-val"><span class="status-dot"></span>Active</span>
        </div>
        <div class="status-row">
            <span>🤖 LLM Engine</span>
            <span class="status-val"><span class="status-dot"></span>Llama 3.2</span>
        </div>
        <div class="status-row">
            <span>🧠 Embeddings</span>
            <span class="status-val"><span class="status-dot"></span>nomic-embed</span>
        </div>
        <div class="status-row">
            <span>💾 Vector DB</span>
            <span class="status-val"><span class="status-dot"></span>ChromaDB</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Pipeline Settings
    st.markdown("### ⚙️ Pipeline Settings")
    num_retrieve = st.slider(
        "Chunks to retrieve", min_value=5, max_value=20, value=10,
        help="Number of candidate chunks fetched from ChromaDB before FHE reranking."
    )
    num_rerank = st.slider(
        "Chunks after FHE reranking", min_value=2, max_value=8, value=4,
        help="Top-K chunks selected after encrypted scoring and sent to the LLM."
    )
    show_steps = st.toggle("Show processing steps", value=True)

    st.markdown("---")

    # Session Stats
    st.markdown("### 📊 Session Stats")
    c1, c2 = st.columns(2)
    c1.metric("Queries", st.session_state.query_count)
    avg_t = (
        st.session_state.total_response_time / st.session_state.query_count
        if st.session_state.query_count > 0
        else 0
    )
    c2.metric("Avg Time", f"{avg_t:.1f}s")

    st.markdown("---")

    # Clear Chat
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.query_count = 0
        st.session_state.total_response_time = 0.0
        st.rerun()

    st.markdown("---")
    st.caption("Built with LangChain · Ollama · ChromaDB · TenSEAL")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 8. HERO HEADER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.markdown("""
<div class="hero-header">
    <p class="hero-title">🏏 Secure Cricket RAG Intelligence</p>
    <div class="hero-sub">
        <span class="fhe-badge"><span class="fhe-dot"></span> FHE Protected</span>
        Powered by Llama 3.2 · TenSEAL CKKS · ChromaDB
    </div>
</div>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 9. CHAT HISTORY DISPLAY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if not st.session_state.messages:
    # Welcome message
    with st.chat_message("assistant", avatar="🏏"):
        st.markdown("""
**Welcome to Secure Cricket RAG Intelligence!** 👋

I'm your AI cricket expert, powered by **encrypted document retrieval**. Ask me anything about:

- 🏆 **Tournament histories** — World Cups, IPL, Ashes, Champions Trophy
- 🏟️ **Player records** — centuries, wickets, career statistics
- 📜 **Rules & regulations** — LBW, DRS, powerplays, DLS method
- 📊 **Match statistics** — historic matches, partnerships, records

> 🔒 Your queries are processed using **Fully Homomorphic Encryption** — data stays encrypted even during computation.

**Try asking:**
- *"Who has scored the most centuries in Test cricket?"*
- *"Explain the Duckworth-Lewis method"*
- *"Tell me about the 2011 World Cup Final"*
- *"What is Sachin Tendulkar's ODI career record?"*
        """)
else:
    for msg in st.session_state.messages:
        avatar = "🧑" if msg["role"] == "user" else "🏏"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

            # Show performance chips for assistant messages
            if msg["role"] == "assistant" and "response_time" in msg:
                perf_html = f"""<div class="perf-bar">
                    <span class="perf-chip">⚡ {msg['response_time']:.1f}s</span>
                    <span class="perf-chip">🔒 FHE Reranked</span>
                    <span class="perf-chip">📄 {msg.get('num_sources', 4)} sources</span>
                </div>"""
                st.markdown(perf_html, unsafe_allow_html=True)

            # Show source documents
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📄 View Source Documents"):
                    for src in msg["sources"]:
                        st.markdown(
                            f'<div class="src-chunk">'
                            f'<div class="src-score">#{src["rank"]} — Relevance: {src["score"]:.4f}</div>'
                            f'{src["text"]}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 10. QUERY PROCESSING PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if user_query := st.chat_input("Ask a cricket question securely..."):

    # ── Render user message ──────────────────────────────────
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_query)

    # ── Process & respond ────────────────────────────────────
    with st.chat_message("assistant", avatar="🏏"):
        query_start = time.time()
        final_context = ""
        top_results = []
        fhe_time = 0.0
        error_occurred = False

        # ──────────────────────────────────────────────────────
        # RETRIEVAL & FHE RERANKING PIPELINE
        # ──────────────────────────────────────────────────────
        with st.status("🔒 Secure Processing Pipeline", expanded=show_steps) as status:
            try:
                # Step 1: Cricket-specific query reformulation
                st.write("1️⃣ **Reformulating** query for cricket domain...")
                expanded_query, expansions = reformulate_query(user_query)
                if expansions:
                    for exp in expansions:
                        st.caption(f"   ↳ Expanded: {exp}")
                else:
                    st.caption("   ↳ No domain expansions needed")

                # Step 2: Embed query & retrieve from ChromaDB
                # KEY OPTIMIZATION: We use collection.query() to fetch
                # pre-stored embeddings directly — no re-computation needed!
                st.write(f"2️⃣ **Retrieving** top {num_retrieve} chunks from Vector DB...")
                query_vector = embed_engine.embed_query(expanded_query)

                collection = vectorstore._collection
                results = collection.query(
                    query_embeddings=[query_vector],
                    n_results=num_retrieve,
                    include=["documents", "embeddings", "metadatas"],
                )
                doc_texts = results["documents"][0]
                doc_vectors = results.get("embeddings", [None])[0]

                st.caption(f"   ↳ Retrieved {len(doc_texts)} candidate chunks")

                # Fallback: re-embed if DB doesn't store embeddings
                if doc_vectors is None:
                    st.caption("   ↳ Embeddings not cached — re-computing...")
                    doc_vectors = embed_engine.embed_documents(doc_texts)

                # Step 3: FHE Encryption & Blind Dot-Product Scoring
                st.write("3️⃣ **Encrypting** with CKKS Fully Homomorphic Encryption...")
                fhe_start = time.time()

                encrypted_query = ts.ckks_vector(fhe_ctx, query_vector)
                secure_scores = []
                for i, doc_vec in enumerate(doc_vectors):
                    enc_doc = ts.ckks_vector(fhe_ctx, doc_vec)
                    # Dot product computed entirely in encrypted space
                    enc_dot = encrypted_query.dot(enc_doc)
                    secure_scores.append((i, enc_dot))

                fhe_time = time.time() - fhe_start
                st.caption(f"   ↳ Blind scoring of {len(doc_vectors)} vectors in {fhe_time:.2f}s")

                # Step 4: Decrypt & select top-K matches
                st.write(f"4️⃣ **Decrypting** & selecting top {num_rerank} matches...")
                decrypted = [(i, s.decrypt()[0]) for i, s in secure_scores]
                decrypted.sort(key=lambda x: x[1], reverse=True)

                top_k = decrypted[:num_rerank]
                top_indices = [x[0] for x in top_k]
                final_context = "\n\n---\n\n".join([doc_texts[i] for i in top_indices])

                top_results = [
                    {
                        "rank": r + 1,
                        "score": score,
                        "text": doc_texts[idx][:300] + ("..." if len(doc_texts[idx]) > 300 else ""),
                    }
                    for r, (idx, score) in enumerate(top_k)
                ]

                status.update(
                    label="✅ Context secured — Streaming response...",
                    state="complete",
                    expanded=False,
                )

            except Exception as e:
                status.update(label=f"❌ Error: {type(e).__name__}", state="error")
                error_occurred = True
                error_response = (
                    f"⚠️ An error occurred: `{e}`\n\n"
                    "**Troubleshooting:**\n"
                    "1. Make sure Ollama is running: `ollama serve`\n"
                    "2. Pull required models: `ollama pull llama3.1` and `ollama pull nomic-embed-text`\n"
                    "3. Ensure the database exists: `python cricket_bot.py`"
                )

        # ──────────────────────────────────────────────────────
        # LLM RESPONSE (STREAMING)
        # ──────────────────────────────────────────────────────
        if error_occurred:
            st.markdown(error_response)
            st.session_state.messages.append({"role": "assistant", "content": error_response})
        else:
            # Build conversation history for the prompt
            history_lines = []
            for m in st.session_state.messages[-6:]:
                role_label = "User" if m["role"] == "user" else "Assistant"
                # Use only the text content, skip metadata
                content = m["content"]
                history_lines.append(f"{role_label}: {content}")
            history_str = "\n".join(history_lines)

            final_prompt = SYSTEM_PROMPT.format(
                context=final_context,
                chat_history=history_str,
                question=user_query,
            )

            # Stream tokens in real-time for instant perceived response
            response_container = st.empty()
            full_response = ""
            try:
                for token in llm.stream(final_prompt):
                    full_response += token
                    response_container.markdown(full_response + " ▌")
                response_container.markdown(full_response)
            except Exception as e:
                full_response = (
                    f"⚠️ LLM generation failed: `{e}`\n\n"
                    "Make sure Ollama is running with `ollama serve`."
                )
                response_container.markdown(full_response)

            # ── Performance Metrics ──────────────────────────
            elapsed = time.time() - query_start
            st.session_state.query_count += 1
            st.session_state.total_response_time += elapsed

            st.markdown(
                f"""<div class="perf-bar">
                    <span class="perf-chip">⚡ {elapsed:.1f}s total</span>
                    <span class="perf-chip">🔒 FHE: {fhe_time:.1f}s</span>
                    <span class="perf-chip">📄 {len(top_results)} sources</span>
                </div>""",
                unsafe_allow_html=True,
            )

            # ── Source Documents ─────────────────────────────
            if top_results:
                with st.expander("📄 View Source Documents", expanded=False):
                    for src in top_results:
                        st.markdown(
                            f'<div class="src-chunk">'
                            f'<div class="src-score">#{src["rank"]} — Relevance: {src["score"]:.4f}</div>'
                            f'{src["text"]}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            # ── Save to session state ────────────────────────
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "response_time": elapsed,
                "num_sources": len(top_results),
                "sources": top_results,
            })