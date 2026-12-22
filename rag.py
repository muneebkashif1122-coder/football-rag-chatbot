"""Shared RAG logic used by app.py, ingest.py and evaluate.py."""
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DATA_DIR = "data/sample_docs"
INDEX_DIR = "faiss_index"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TOP_K = 3

PROMPT = ChatPromptTemplate.from_template(
    """You are a football assistant. Answer using ONLY the context below.
If the answer is not in the context, reply exactly: "I don't know based on the provided documents."

Context:
{context}

Question: {question}

Answer clearly and concisely:"""
)


def load_documents():
    """Load all .txt and .pdf files from DATA_DIR."""
    docs = DirectoryLoader(
        DATA_DIR, glob="**/*.txt", loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},  # Windows default breaks accented names
    ).load()
    docs += DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader).load()
    if not docs:
        raise ValueError(f"No .txt or .pdf files found in '{DATA_DIR}'.")
    return docs


def build_index(embeddings):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(load_documents())
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(INDEX_DIR)
    return store


def get_vectorstore():
    """Load the saved index, or build it on first run."""
    embeddings = FastEmbedEmbeddings()
    if os.path.exists(INDEX_DIR):
        # Safe only because we load an index this project created itself.
        return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    return build_index(embeddings)


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found. Add it to a .env file (see .env.example).")
    return ChatGroq(model=GROQ_MODEL, api_key=api_key, temperature=0.2)


def answer_question(question, store, llm):
    """Return (answer, retrieved_documents)."""
    docs = store.similarity_search(question, k=TOP_K)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    response = (PROMPT | llm).invoke({"context": context, "question": question})
    return response.content, docs
