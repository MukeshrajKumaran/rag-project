"""
RETRIEVER.PY — The "search" phase of RAG
==========================================

At query time, we:
  1. Embed the user's question into a vector
  2. Find the k most similar chunks in ChromaDB (cosine similarity)
  3. Return those chunks as context for the LLM

SIMILARITY SEARCH VISUALIZED:
------------------------------
Imagine embeddings in 2D (they're actually 384D):

     "What is photosynthesis?"  ← query vector
              ↓ embed
              *  ← query point in vector space
           /
          /  ← small distance (similar)
      [chunk: "Photosynthesis converts sunlight..."]
      [chunk: "Plants absorb CO2 through..."]

      [chunk: "The French Revolution began..."] ← far away, not retrieved
"""

from ingest import get_embeddings, get_or_create_vectorstore, CHROMA_PERSIST_DIR
from langchain_community.vectorstores import Chroma


def get_retriever(k: int = 4):
    """
    Returns a LangChain retriever object.

    k=4 means we retrieve the 4 most similar chunks.
    More chunks = more context for the LLM, but also more tokens used.
    Finding the right k is an empirical tuning problem.

    search_type options:
      "similarity"       → pure cosine similarity (default)
      "mmr"              → Maximum Marginal Relevance — balances similarity
                           WITH diversity, avoids returning 4 near-identical chunks
    """
    embeddings = get_embeddings()
    vectorstore = get_or_create_vectorstore(embeddings)

    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4 ,
            "fetch_k": 10,   # MMR: fetch 10 candidates, then pick 4 diverse ones
            "lambda_mult": 0.7  # 0 = max diversity, 1 = max similarity
        }
    )


def retrieve_context(query: str, k: int = 4) -> list[dict]:
    """
    Direct retrieval — returns list of {text, source, page} dicts.
    Used for debugging and displaying sources in the UI.
    """
    embeddings = get_embeddings()
    vectorstore = get_or_create_vectorstore(embeddings)

    # similarity_search_with_score returns [(Document, score), ...]
    # score is cosine distance (lower = more similar for some backends,
    # higher for others — Chroma returns 0-1 where 1 is most similar)
    results = vectorstore.similarity_search_with_relevance_scores(query, k=k)

    context_chunks = []
    for doc, score in results:
        context_chunks.append({
            "text": doc.page_content,
            "source": doc.metadata.get("source_file", "unknown"),
            "page": doc.metadata.get("page", "?"),
            "relevance_score": round(score, 4)
        })

    return context_chunks
