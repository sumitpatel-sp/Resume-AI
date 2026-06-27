"""
rag_pipeline.py — FAISS Vector Search for Job Descriptions
===========================================================

WHAT IS FAISS?
  FAISS (Facebook AI Similarity Search) is a library that lets us do
  "semantic search" — finding text that is SIMILAR IN MEANING, not just
  matching exact words.

HOW WE USE IT HERE:
  1. We take the job description text and split it into small chunks
  2. We convert each chunk into a vector (a list of numbers that captures meaning)
     using an embedding model (BAAI/bge-small-en-v1.5)
  3. We store all those vectors in a FAISS index
  4. When we want relevant context, we search: "find chunks most similar to this query"

WHY DO WE DO THIS?
  Job descriptions can be very long. Instead of sending the ENTIRE JD to the AI
  (which would use too many tokens), we only send the MOST RELEVANT parts.
  This makes the AI's analysis more focused and cheaper to run.

THE TWO FUNCTIONS YOU NEED:
  build_faiss_index(text)        → reads the text, builds the search index
  retrieve_context(index, query) → searches the index, returns the best matching chunks
"""

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

from config import EMBEDDING_MODEL, TOP_K_RETRIEVAL
from utils.preprocessing import clean_text, chunk_text


def build_faiss_index(text: str) -> FAISS:
    """
    Split the given text into chunks and build a FAISS vector index from them.

    Steps:
      1. Clean the text (remove extra whitespace etc.)
      2. Split into chunks of ~400 words each
      3. Convert chunks to vectors using the embedding model
      4. Store vectors in a FAISS index and return it

    This is called with the job description text before every analysis.
    """
    text = clean_text(text)
    chunks = chunk_text(text)                              # split into small pieces
    embedding_model = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)  # loads the embedding model
    index = FAISS.from_texts(chunks, embedding_model)     # build the vector index
    return index


def retrieve_context(faiss_index: FAISS, query: str, k: int = TOP_K_RETRIEVAL) -> str:
    """
    Search the FAISS index and return the most relevant text chunks.

    Args:
      faiss_index: the index built by build_faiss_index()
      query:       what we're searching for (e.g. the resume text)
      k:           how many chunks to return (default = TOP_K_RETRIEVAL from config)

    Returns a single string with the top-k most relevant chunks joined together.
    This string is passed to the LLM as "relevant context" in the prompt.
    """
    matching_docs = faiss_index.similarity_search(query, k=k)
    return "\n\n".join(doc.page_content for doc in matching_docs)