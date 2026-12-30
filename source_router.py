from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable


QueryHandler = Callable[[str], Any]

SOURCE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "csv": (
        "csv",
        "table",
        "row",
        "column",
        "average",
        "sum",
        "total",
        "count",
        "max",
        "min",
        "filter",
        "population",
        "dataset",
    ),
    "notes": (
        "note",
        "save",
        "remember",
        "write down",
        "todo",
        "reminder",
        "log",
    ),
    "pdf": (
        "pdf",
        "page",
        "section",
        "chapter",
        "appendix",
    ),
    "rag": (
        "document",
        "docs",
        "policy",
        "guide",
        "summarize",
        "explain",
        "compare",
        "context",
    ),
}


@dataclass
class RouteDecision:
    question: str
    selected_sources: list[str]
    scores: dict[str, int]
    reason: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class MultiSourceRouter:
    """Selects and executes matching query engines with fallback and JSONL logging."""

    def __init__(
        self,
        handlers: dict[str, QueryHandler],
        default_source: str = "rag",
        log_path: str | Path = "data/query_history.jsonl",
    ) -> None:
        if not handlers:
            raise ValueError("Provide at least one source handler.")
        self.handlers = handlers
        self.default_source = (
            default_source if default_source in handlers else next(iter(handlers))
        )
        self.log_path = Path(log_path)

    def decide(self, question: str, max_sources: int = 2) -> RouteDecision:
        cleaned = question.strip().lower()
        scores: dict[str, int] = {}

        for source in self.handlers:
            keywords = SOURCE_KEYWORDS.get(source, ())
            score = sum(
                1
                for kw in keywords
                if re.search(rf"\b{re.escape(kw)}\b", cleaned)
            )
            scores[source] = score

        ranked = [
            source
            for source, score in sorted(
                scores.items(), key=lambda item: item[1], reverse=True
            )
            if score > 0
        ]

        if ranked:
            selected = ranked[:max_sources]
            reason = f"Matched keywords for: {', '.join(selected)}"
        else:
            selected = [self.default_source]
            reason = f"No keyword match; using default source '{self.default_source}'"

        return RouteDecision(
            question=question,
            selected_sources=selected,
            scores=scores,
            reason=reason,
        )

    def query(self, question: str, max_sources: int = 2) -> dict[str, Any]:
        decision = self.decide(question, max_sources=max_sources)
        answers: dict[str, str] = {}
        errors: dict[str, str] = {}

        for source in decision.selected_sources:
            try:
                answers[source] = str(self.handlers[source](question))
            except Exception as exc:
                errors[source] = f"{type(exc).__name__}: {exc}"

        if not answers and self.default_source not in decision.selected_sources:
            try:
                answers[self.default_source] = str(
                    self.handlers[self.default_source](question)
                )
            except Exception as exc:
                errors[self.default_source] = f"{type(exc).__name__}: {exc}"

        payload = {
            "timestamp": decision.timestamp,
            "question": question,
            "selected_sources": decision.selected_sources,
            "reason": decision.reason,
            "answers": answers,
            "errors": errors,
        }
        self._append_log(payload)
        return payload


    def _append_log(self, payload: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
