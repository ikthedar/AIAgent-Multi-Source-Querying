"""
RAG Document Processing Pipeline
Prepares raw documents so an AI model can search and reference them:
  • Document Loading: Reads local files (PDF, DOCX, TXT, MD), directories, or web URLs.
  • Text Cleaning: Removes unnecessary formatting, page numbers, and extra whitespace.
  • Chunking: Splits large documents into smaller, overlapping pieces to preserve context.
  • Enrichment & Deduplication: Adds chunk IDs/metadata and removes duplicate text.
  • Vector Storage: Saves processed chunks locally to a FAISS vector index.
"""

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_directory(
    dir_path: str, allowed_extensions: tuple = (".pdf", ".docx", ".txt", ".md")
) -> List[str]:
    """Recursively collects all supported file paths from a directory."""
    path = Path(dir_path)
    if not path.is_dir():
        raise NotADirectoryError(f"Directory not found: {dir_path}")

    return [
        str(file)
        for file in path.rglob("*")
        if file.is_file() and file.suffix.lower() in allowed_extensions
    ]


def load_document(source: str) -> List[Document]:
    """Loads a local file (PDF, DOCX, TXT, MD) or a web URL."""
    if source.startswith(("http://", "https://")):
        loader = WebBaseLoader(source)
        return loader.load()

    if not os.path.exists(source):
        raise FileNotFoundError(f"File not found: {source}")

    ext = os.path.splitext(source)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(source)
    elif ext == ".docx":
        loader = Docx2txtLoader(source)
    elif ext in [".txt", ".md"]:
        loader = TextLoader(source, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    return loader.load()


def clean_text(text: str) -> str:
    """Removes extra whitespace, weird line breaks, and standalone page numbers."""
    # Replace multiple newlines with a double newline (preserves paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Replace multiple spaces or tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Remove standalone page numbers (e.g., "Page 1" or just "1" on its own line)
    text = re.sub(r"(?m)^\s*(Page\s*)?\d+\s*$", "", text)
    return text.strip()


def enrich_and_deduplicate(
    chunks: List[Document], extra_metadata: Optional[Dict[str, Any]] = None
) -> List[Document]:
    """Adds deterministic IDs, chunk indices, custom tags, and removes exact duplicates."""
    seen_hashes = set()
    unique_chunks = []

    for idx, chunk in enumerate(chunks):
        content_hash = hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()

        if content_hash in seen_hashes:
            continue
        seen_hashes.add(content_hash)

        # Enrich metadata for better citation & filtering during retrieval
        chunk.metadata["chunk_id"] = content_hash[:12]
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["char_count"] = len(chunk.page_content)

        if extra_metadata:
            chunk.metadata.update(extra_metadata)

        unique_chunks.append(chunk)

    print(
        f"Deduplication complete: {len(chunks)} -> {len(unique_chunks)} unique chunks."
    )
    return unique_chunks


def process_documents(
    sources: List[str],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """Full pipeline: Load -> Clean -> Chunk -> Enrich & Deduplicate."""
    raw_docs = []
    for src in sources:
        # Automatically expand directories if passed into the sources list
        if os.path.isdir(src):
            dir_files = load_directory(src)
            print(f"Found {len(dir_files)} files in directory: {src}")
            for file_path in dir_files:
                print(f"Loading: {file_path}")
                raw_docs.extend(load_document(file_path))
        else:
            print(f"Loading: {src}")
            raw_docs.extend(load_document(src))

    # Clean each document's text while keeping its metadata
    for doc in raw_docs:
        doc.page_content = clean_text(doc.page_content)

    # Split text into overlapping chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(raw_docs)
    print(f"Created {len(chunks)} chunks from {len(raw_docs)} raw pages/documents.")

    # Deduplicate and attach metadata
    return enrich_and_deduplicate(chunks, extra_metadata=extra_metadata)


def save_to_vectorstore(
    chunks: List[Document], embeddings: Embeddings, index_path: str = "faiss_index"
) -> FAISS:
    """Embeds chunks and saves the vector index locally."""
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_path)
    print(f"Saved {len(chunks)} vectors to '{index_path}'.")
    return vectorstore


def load_vectorstore(
    embeddings: Embeddings, index_path: str = "faiss_index"
) -> FAISS:
    """Loads an existing local FAISS vector index."""
    return FAISS.load_local(
        index_path, embeddings, allow_dangerous_deserialization=True
    )


# --- Example Usage ---
if __name__ == "__main__":
    # Replace these with your actual file paths, folder paths, or URLs
    sample_sources = [
        "sample.pdf",
        # "./my_docs_folder",
        # "https://example.com",
    ]

    # Create a dummy file just so the script runs out-of-the-box if needed
    if not os.path.exists("sample.pdf") and sample_sources == ["sample.pdf"]:
        with open("sample.txt", "w", encoding="utf-8") as f:
            f.write(
                "This is a sample document.\n\n\n   It has messy spacing.   \nPage 1\n"
            )
        sample_sources = ["sample.txt"]

    processed_chunks = process_documents(
        sources=sample_sources,
        chunk_size=600,
        chunk_overlap=100,
        extra_metadata={"pipeline_version": "1.0"},
    )

    # Preview the output
    for i, chunk in enumerate(processed_chunks[:3]):
        print(f"\n--- Chunk {i + 1} (Metadata: {chunk.metadata}) ---")
        print(chunk.page_content)

    # Example: Uncomment below once you have an embedding model configured
    # from langchain_openai import OpenAIEmbeddings
    # embeddings = OpenAIEmbeddings()
    # save_to_vectorstore(processed_chunks, embeddings, index_path="faiss_index")
