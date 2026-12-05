import os
import re
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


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
    """Removes extra whitespace, weird line breaks, and non-printable characters."""
    # Replace multiple newlines with a double newline (preserves paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Replace multiple spaces or tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Remove standalone page numbers (e.g., "Page 1" or just "1" on its own line)
    text = re.sub(r"(?m)^\s*(Page\s*)?\d+\s*$", "", text)
    return text.strip()


def process_documents(
    sources: List[str], chunk_size: int = 800, chunk_overlap: int = 150
) -> List[Document]:
    """Full pipeline: Load -> Clean -> Chunk."""
    raw_docs = []
    for src in sources:
        print(f"Loading: {src}")
        raw_docs.extend(load_document(src))

    # Clean each document's text while keeping its metadata (source, page number, etc.)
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
    return chunks





# This is a  Python script used to prepare raw documents so an AI model can search and reference them.
"""
• Document Loading. Reads raw external files (such as PDFs, Word docs, Markdown, or web pages) using tools like PyPDF2, LangChain, or LlamaIndex.
• Text Cleaning. Removes unnecessary formatting, headers, footers, or extra whitespace so the text is clean and consistent.
• Chunking (Text Splitting). Breaks large documents into smaller, overlapping pieces (e.g., 500–1,000 characters) so they fit within an AI model's context limits and preserve meaning across boundaries.
"""
