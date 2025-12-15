import os
import sys
from langchain_community.document_loaders import PyPDFLoader

# Using the new import path for recent LangChain versions
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- Configuration ---
MANUAL_PATH = "data/technical_manuals/IPC_Standard_SOP.pdf"
DB_PATH = "data/vector_db"

# We use a robust local embedding model. 
# 'all-MiniLM-L6-v2' is the industry standard for fast, lightweight semantic search.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

def build_vector_db():
    """
    Ingests the Technical Manual PDF into a local Vector Database (ChromaDB).
    This creates the "Long Term Memory" for the agent.
    """
    if not os.path.exists(MANUAL_PATH):
        print(f"  Error: Manual not found at {MANUAL_PATH}")
        print("   Did you run 'generate_manual.py'?")
        return

    print(f" Loading manual from: {MANUAL_PATH}")
    loader = PyPDFLoader(MANUAL_PATH)
    documents = loader.load()

    # Split text into chunks.
    # chunk_size=500: Enough to capture a full defect definition + root cause.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    texts = text_splitter.split_documents(documents)
    print(f" Split manual into {len(texts)} knowledge chunks.")

    # Initialize Embedding Model (Local - Runs on CPU/MPS)
    print(f" Loading embedding model ({EMBEDDING_MODEL_NAME})...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # Create/Update Vector DB
    # This persists the database to disk so we don't have to rebuild it every time.
    print(f" Indexing knowledge into ChromaDB at {DB_PATH}...")
    vector_db = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        persist_directory=DB_PATH
    )
    
    print(" Knowledge Base built successfully!")

def get_retriever():
    """
    Returns a retriever object that the Agent can use to look up info.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    return vector_db.as_retriever(search_kwargs={"k": 1})

def test_query(query_text):
    """
    Debug function to see what the database retrieves for a specific defect.
    """
    print(f" Querying Knowledge Base for: '{query_text}'")
    retriever = get_retriever()
    
    # Updated for LangChain 0.2.0+: get_relevant_documents -> invoke
    docs = retriever.invoke(query_text)
    
    if docs:
        print("\n Found relevant SOP:")
        print("-" * 40)
        print(docs[0].page_content)
        print("-" * 40)
    else:
        print(" No relevant info found.")

if __name__ == "__main__":
    # If arguments provided, query the DB. Otherwise, build it.
    if len(sys.argv) > 1:
        test_query(sys.argv[1])
    else:
        build_vector_db()