
import time
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

loader = DirectoryLoader(
   r"C:\Users\vikra\Videos\airtel_internship\RAG\cricket_data",
   glob="*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'}
)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vectorstore = Chroma(
    persist_directory="cricket_embeddings",
    embedding_function=embeddings
)

batch_size = 100

for i in range(0, len(chunks), batch_size):
    batch = chunks[i : i + batch_size]
    vectorstore.add_documents(batch)
    time.sleep(0.5)