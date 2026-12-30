"""Query the local CampusCycle ChromaDB store and generate grounded answers.

Usage:
    python backend/rag/rag_service.py "What is the winning model's RMSLE?"
    python backend/rag/rag_service.py "Why did errors spike in rain?" --retrieve-only
    python backend/rag/rag_service.py --batch --retrieve-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

REPO_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = REPO_ROOT / "backend" / "chroma_db"
TEST_QUESTIONS_PATH = Path(__file__).resolve().parent / "test_questions.json"
COLLECTION_NAME = "campuscycle_kb"

if load_dotenv is not None:
    load_dotenv(REPO_ROOT / ".env")

SYSTEM_PROMPT = """You are the CampusCycle analytics assistant.
Answer the user's question strictly using ONLY the provided knowledge base excerpts.

Rules:
1. Do not invent numbers, dates, rankings, or causes not supported by the excerpts.
2. Cite the supporting source file and section name inline or at the end.
3. If the question asks for a live numerical rental forecast (e.g., predicting demand
   for specific future weather/hour inputs), explain that predictions require the trained
   ML model at `backend/models/best_model_gb_log1p.joblib` rather than this text assistant.
4. If the question asks for a live calculation or filter over the raw/cleaned dataset
   (e.g., arbitrary averages over `dataset/cleaned_train.csv`), explain that it requires
   direct pandas/SQL querying instead of text retrieval.
5. If the excerpts do not contain the answer, say so clearly."""


def retrieve(question: str, top_k: int | None = None) -> list[dict]:
    """Retrieve the top-k most relevant knowledge base chunks from ChromaDB."""
    import chromadb
    from chromadb.utils import embedding_functions

    if not CHROMA_DIR.exists():
        raise RuntimeError(
            f"Vector DB not found at {CHROMA_DIR}. "
            "Run `python backend/rag/ingest.py` first."
        )

    k = top_k if top_k is not None else int(os.getenv("RAG_TOP_K", "4"))
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' not found. "
            "Run `python backend/rag/ingest.py` first."
        ) from exc

    total = collection.count()
    if total == 0:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' is empty. "
            "Run `python backend/rag/ingest.py` again."
        )

    n_results = max(1, min(k, total))
    res = collection.query(query_texts=[question], n_results=n_results)

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    chunks: list[dict] = []
    for doc, meta, dist in zip(docs, metas, dists):
        chunks.append(
            {
                "source": meta.get("source", "unknown"),
                "section": meta.get("section", "unknown"),
                "distance": round(float(dist), 4),
                "text": doc,
            }
        )
    return chunks


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """Assemble grounded system and user messages for the LLM."""
    context_blocks = []
    for idx, ch in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- Excerpt {idx} ({ch['source']} | {ch['section']}) ---\n{ch['text']}"
        )
    context_text = "\n\n".join(context_blocks)
    user_prompt = (
        f"Knowledge Base Excerpts:\n\n{context_text}\n\n"
        f"User Question: {question}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def ask(question: str, top_k: int | None = None) -> dict:
    """Run full Retrieve + Generate RAG pipeline using an OpenAI-compatible API."""
    from openai import OpenAI

    chunks = retrieve(question, top_k=top_k)

    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    if not base_url or not model or model == "your_model_id_here":
        raise RuntimeError(
            "Missing LLM configuration. Copy `.env.example` to `.env` and set "
            "LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL (or run with --retrieve-only)."
        )

    is_local = "localhost" in base_url or "127.0.0.1" in base_url
    if not api_key or api_key == "your_api_key_here":
        if is_local:
            api_key = "ollama"
        else:
            raise RuntimeError(
                "Missing LLM_API_KEY in `.env` (or pass --retrieve-only to test search)."
            )

    client = OpenAI(base_url=base_url, api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=build_messages(question, chunks),
        temperature=0.1,
    )
    answer = response.choices[0].message.content or ""

    return {
        "question": question,
        "answer": answer.strip(),
        "sources": [
            {
                "source": ch["source"],
                "section": ch["section"],
                "distance": ch["distance"],
            }
            for ch in chunks
        ],
    }


def print_result(question: str, chunks: list[dict], answer: str | None = None) -> None:
    print(f"\nQuestion: {question}")
    if answer is not None:
        print(f"\nAnswer:\n{answer}")
    print("\nRetrieved Sources:")
    for idx, ch in enumerate(chunks, start=1):
        print(
            f"  {idx}. {ch['source']} | {ch['section']} "
            f"(distance={ch['distance']})"
        )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Query CampusCycle's RAG knowledge base."
    )
    parser.add_argument("question", nargs="?", help="Question to ask.")
    parser.add_argument(
        "--top-k", type=int, default=None, help="Number of chunks to retrieve."
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Show retrieved ChromaDB chunks without calling an LLM API.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run all questions from backend/rag/test_questions.json.",
    )
    args = parser.parse_args()

    if args.batch:
        cases = json.loads(TEST_QUESTIONS_PATH.read_text(encoding="utf-8"))
        questions = [item["question"] for item in cases]
    elif args.question:
        questions = [args.question]
    else:
        parser.error("Provide a question or use --batch.")
        return

    for q in questions:
        try:
            if args.retrieve_only:
                chunks = retrieve(q, top_k=args.top_k)
                print_result(q, chunks, answer=None)
            else:
                result = ask(q, top_k=args.top_k)
                print_result(q, result["sources"], answer=result["answer"])
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
        print("-" * 60)


if __name__ == "__main__":
    main()
