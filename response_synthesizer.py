from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import Callable, Iterable, List, Optional


@dataclass(frozen=True)
class SourceResult:
    """Normalized output from any query engine (CSV, PDF, notes, or RAG)."""

    source_type: str
    origin: str
    content: str
    score: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SynthesizedAnswer:
    """Final merged response with traceable citations and per-source status."""

    query: str
    answer: str
    citations: List[str]
    used_results: List[SourceResult]
    errors: dict


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _fingerprint(text: str) -> str:
    normalized = _normalize_text(text).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def deduplicate_results(
    results: Iterable[SourceResult],
    min_chars: int = 20,
) -> List[SourceResult]:
    """Keep the highest-scoring copy of each distinct snippet."""
    ranked = sorted(results, key=lambda item: item.score, reverse=True)
    seen: set[str] = set()
    unique: List[SourceResult] = []

    for item in ranked:
        cleaned = _normalize_text(item.content)
        if len(cleaned) < min_chars:
            continue
        digest = _fingerprint(cleaned)
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(
            SourceResult(
                source_type=item.source_type,
                origin=item.origin,
                content=cleaned,
                score=item.score,
                metadata=dict(item.metadata),
            )
        )
    return unique


def build_synthesis_prompt(
    query: str,
    results: List[SourceResult],
    max_context_chars: int = 8000,
) -> tuple[str, List[SourceResult], List[str]]:
    """Assemble a citation-ready prompt within a character budget."""
    blocks: List[str] = []
    used: List[SourceResult] = []
    citations: List[str] = []
    total_chars = 0

    for idx, item in enumerate(results, start=1):
        label = f"[{idx}] ({item.source_type.upper()}: {item.origin})"
        block = f"{label}\n{item.content}"
        if total_chars + len(block) > max_context_chars and blocks:
            break
        blocks.append(block)
        used.append(item)
        citations.append(label)
        total_chars += len(block)

    context = "\n\n".join(blocks) if blocks else "No relevant context was retrieved."
    prompt = (
        "Answer the user question using only the numbered source blocks below.\n"
        "Cite supporting claims inline with their bracketed number (for example, [1]).\n"
        "If sources disagree, state both values and cite each source.\n"
        "If the context does not contain the answer, say so plainly.\n\n"
        f"Question: {query.strip()}\n\n"
        f"Sources:\n{context}\n\n"
        "Answer:"
    )
    return prompt, used, citations


def synthesize_multi_source_answer(
    query: str,
    raw_results: Iterable[SourceResult],
    llm_callable: Optional[Callable[[str], str]] = None,
    errors: Optional[dict] = None,
    max_context_chars: int = 8000,
) -> SynthesizedAnswer:
    """Merge multi-engine results and generate a cited final answer."""
    recorded_errors = dict(errors or {})
    unique_results = deduplicate_results(raw_results)

    if not unique_results:
        return SynthesizedAnswer(
            query=query,
            answer="No usable context was returned from the routed sources.",
            citations=[],
            used_results=[],
            errors=recorded_errors,
        )

    prompt, used, citations = build_synthesis_prompt(
        query=query,
        results=unique_results,
        max_context_chars=max_context_chars,
    )

    if llm_callable is None:
        fallback_lines = [
            f"[{i}] {item.content}" for i, item in enumerate(used, start=1)
        ]
        answer_text = "\n".join(fallback_lines)
    else:
        answer_text = llm_callable(prompt).strip()

    return SynthesizedAnswer(
        query=query,
        answer=answer_text,
        citations=citations,
        used_results=used,
        errors=recorded_errors,
    )


if __name__ == "__main__":
    sample_results = [
        SourceResult(
            source_type="csv",
            origin="data/sales.csv",
            content="Q4 revenue totaled $142,500 across 310 orders.",
            score=0.92,
        ),
        SourceResult(
            source_type="pdf",
            origin="data/annual_report.pdf",
            content="Q4 revenue reached $142,500 with a 28% gross margin.",
            score=0.86,
        ),
        SourceResult(
            source_type="note",
            origin="notes.txt",
            content="Q4 revenue totaled $142,500 across 310 orders.",
            score=0.70,
        ),
    ]

    output = synthesize_multi_source_answer(
        query="What was Q4 revenue and gross margin?",
        raw_results=sample_results,
    )
    print(output.answer)
    print("\nCitations:", ", ".join(output.citations))
