# rag_pipeline.py

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

from config import EMBEDDING_MODEL, TOP_K_RETRIEVAL
from utils.preprocessing import clean_text, chunk_text


def get_embedding_model():
    return FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)


def build_faiss_index(jd_text: str, api_key: str = ""):
    jd_text = clean_text(jd_text)
    chunks = chunk_text(jd_text)

    embedding = get_embedding_model()

    return FAISS.from_texts(chunks, embedding)


def retrieve_context(faiss_index, query: str, k: int = TOP_K_RETRIEVAL):
    docs = faiss_index.similarity_search(query, k=k)
    return "\n\n".join([doc.page_content for doc in docs])