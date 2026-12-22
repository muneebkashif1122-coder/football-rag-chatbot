"""Rebuild the FAISS index. Run after changing documents: python ingest.py"""
from langchain_community.embeddings import FastEmbedEmbeddings

from rag import INDEX_DIR, build_index

if __name__ == "__main__":
    store = build_index(FastEmbedEmbeddings())
    print(f"Saved {store.index.ntotal} chunks to '{INDEX_DIR}/'.")
