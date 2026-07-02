import os
import time
import requests
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = r"C:\Users\vikra\Videos\airtel_internship\RAG\cricket_data"
DB_DIR = "cricket_embeddings"
os.makedirs(DATA_DIR, exist_ok=True)

# The foundational encyclopedia of how cricket is played
wiki_pages = [
    "Cricket",                     # Main history and overview
    "Laws_of_Cricket",             # Official rules
    "Glossary_of_cricket_terms",   # What a yorker, maiden, googly, and century are
    "Fielding_(cricket)",          # Slip, gully, cover, mid-wicket positions
    "Dismissal_(cricket)",         # Bowled, LBW, Run Out, Stumped, Caught
    "Forms_of_cricket",            # Difference between Test, ODI, and T20
    "Batting_(cricket)",           # Types of shots (sweep, cover drive, pull)
    "Bowling_(cricket)",           # Spin vs Pace, swing, seam
    "Umpire_(cricket)",            # Officiating and DRS (Decision Review System)
    "Cricket_pitch"                # The pitch, creases, and stumps
]

print("1. Downloading Complete Cricket Encyclopedia from Wikipedia...")
new_file_paths = []

headers = {
    "User-Agent": "CricketRAGBot/1.0 (Contact: local_project@example.com)"
}

for page in wiki_pages:
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "titles": page,
        "format": "json"
    }
    
    try:
        response = requests.get(url, params=params, headers=headers)
        response.raise_for_status()
        data = response.json()
        
        pages_dict = data["query"]["pages"]
        for page_id, page_data in pages_dict.items():
            if page_id == "-1":
                print(f"❌ Could not find Wikipedia page for: {page}")
                continue
                
            title = page_data["title"].replace(" ", "_").replace("/", "_")
            text = page_data.get("extract", "")
            
            file_path = os.path.join(DATA_DIR, f"{title}_Wiki.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"TITLE: {title}\nSOURCE: Wikipedia\n\n{text}")
                
            new_file_paths.append(file_path)
            print(f"✔️ Downloaded and saved: {title}_Wiki.txt")
            
    except Exception as e:
        print(f"❌ Skipped '{page}' due to connection issue: {e}")
        
    time.sleep(1) 

print("\n2. Loading the foundational documents...")
docs = []
for file_path in new_file_paths:
    if os.path.exists(file_path):
        loader = TextLoader(file_path, encoding='utf-8')
        docs.extend(loader.load())

if not docs:
    print("No new documents were successfully downloaded. Exiting.")
    exit()

print("3. Splitting into chunks...")
# We use larger chunks here so the AI can read whole rules in context
splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
chunks = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="nomic-embed-text")

print("4. Connecting to EXISTING database...")
vectorstore = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embeddings
)

print(f"5. Appending {len(chunks)} rulebook chunks to the AI's brain...")
batch_size = 100
for i in range(0, len(chunks), batch_size):
    batch = chunks[i : i + batch_size]
    vectorstore.add_documents(batch)
    time.sleep(0.5)

print("\n✅ Success! Your chatbot now fully understands the rules, slang, and mechanics of cricket.")