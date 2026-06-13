"""
CHAIN.PY — The "generation" phase of RAG
==========================================

CONVERSATION HISTORY IN RAG
-----------------------------
Standard RAG has no memory — every question is independent.
To support follow-ups like "tell me more about that", we inject
the last N turns of conversation into the prompt.

The history is passed from the frontend and formatted like:
  Human: What are Mukesh's skills?
  Assistant: His skills include UART, SPI, I2C...
  Human: Which of those are hardware protocols?  ← current question

The LLM can now resolve "those" by looking at the prior turn.
This is called "conversational RAG" or "multi-turn RAG".

NOTE: History does NOT affect retrieval — we still embed the current
question for vector search. A more advanced approach (query rewriting)
would rewrite the question using history before retrieval.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from retriever import get_retriever, retrieve_context

load_dotenv()


def get_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY")
    )


RAG_PROMPT = ChatPromptTemplate.from_template("""
You are a helpful assistant that answers questions based on the provided context.

CONTEXT (retrieved from documents):
{context}

CONVERSATION HISTORY:
{history}

CURRENT QUESTION: {question}

INSTRUCTIONS:
- Answer using ONLY information from the context above
- Use the conversation history to understand follow-up questions
- If the context doesn't contain enough information, say "I don't have enough information in the uploaded documents to answer this"
- Be concise and direct

ANSWER:
""")


def format_docs(docs) -> str:
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "document")
        page = doc.metadata.get("page", "?")
        formatted.append(f"[Source {i}: {source}, Page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def format_history(history: list[dict]) -> str:
    """
    Converts list of {role, text} dicts into a readable string for the prompt.
    We cap at the last 6 messages (3 turns) to avoid bloating the context window.
    """
    if not history:
        return "No prior conversation."

    recent = history[-6:]  # last 3 turns
    lines = []
    for msg in recent:
        role = "Human" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['text']}")
    return "\n".join(lines)


def query_rag(question: str, history: list[dict] = None) -> dict:
    """
    Full RAG query with optional conversation history.
    history = [{"role": "user"/"assistant", "text": "..."}, ...]
    """
    if history is None:
        history = []

    retriever = get_retriever(k=4)
    llm = get_llm()

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
            "history": RunnableLambda(lambda _: format_history(history))
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    answer = rag_chain.invoke(question)
    sources = retrieve_context(question, k=4)

    return {
        "answer": answer,
        "sources": sources
    }
