"""Build the local ChromaDB vector store from docs/knowledge_base/*.md.

Usage:
    python backend/rag/ingest.py
    python backend/rag/ingest.py --dry-run
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs" / "knowledge_base"
CHROMA_DIR = REPO_ROOT / "backend" / "chroma_db"
COLLECTION_NAME = "campuscycle_kb"


def chunk_markdown(text: str, source_file: str) -> list[dict]:
    """Split a Markdown file on `## ` headings while keeping tables intact."""
    lines = text.splitlines()
    doc_title = Path(source_file).stem
    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    # Split at start of every level-2 heading (`## `)
    raw_sections = re.split(r"(?m)^(?=##\s+)", text.strip())
    chunks: list[dict] = []

    for section in raw_sections:
        section = section.strip()
        if not section:
            continue

        sec_lines = section.splitlines()
        first_line = sec_lines[0].strip()

        if first_line.startswith("## "):
            section_title = first_line[3:].strip()
            body = "\n".join(sec_lines[1:]).strip()
        else:
            # Skip short file-header/metadata preambles above the first `## `
            section_title = "Overview"
            body = "\n".join(
                ln for ln in sec_lines if not ln.startswith("# ")
            ).strip()
            if len(body) < 120:
                continue

        if len(body) < 40:
            continue

        chunk_text = (
            f"[Document: {doc_title}]\n"
            f"[Source: {source_file} | Section: {section_title}]\n\n"
            f"{section}"
        )
        chunks.append(
            {
                "id": f"{source_file}::chunk_{len(chunks):02d}",
                "text": chunk_text,
                "metadata": {
                    "source": source_file,
                    "doc_title": doc_title,
                    "section": section_title,
                },
            }
        )

    return chunks


def load_all_chunks(docs_dir: Path = DOCS_DIR) -> list[dict]:
    if not docs_dir.exists():
        raise FileNotFoundError(
            f"Knowledge base folder not found: {docs_dir}\n"
            "Make sure docs/knowledge_base/*.md files are present."
        )

    md_files = sorted(docs_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in: {docs_dir}")

    all_chunks: list[dict] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        file_chunks = chunk_markdown(text, md_path.name)
        print(f"Parsed {md_path.name}: {len(file_chunks)} chunk(s)")
        all_chunks.extend(file_chunks)

    return all_chunks


def build_vector_db(chunks: list[dict], chroma_dir: Path = CHROMA_DIR) -> None:
    import chromadb
    from chromadb.utils import embedding_functions

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    # Recreate collection so deleted or renamed sections do not stay stale
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(
        f"Indexed {collection.count()} chunk(s) into "
        f"collection '{COLLECTION_NAME}' at {chroma_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest CampusCycle Markdown docs into local ChromaDB."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and preview chunks without writing to ChromaDB.",
    )
    args = parser.parse_args()

    try:
        chunks = load_all_chunks()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print(f"\nDry run complete: {len(chunks)} total chunk(s).")
        for c in chunks:
            meta = c["metadata"]
            print(
                f"  - {c['id']} | section='{meta['section']}' "
                f"({len(c['text'])} chars)"
            )
        return

    build_vector_db(chunks)


if __name__ == "__main__":
    main()
