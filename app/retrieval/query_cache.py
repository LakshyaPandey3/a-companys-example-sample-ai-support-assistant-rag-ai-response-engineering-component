import hashlib
import json
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.retrieval.query_rewriter import QueryRewriter

CACHE_VERSION = 1


class CachedQueryRewriter:
    """Add persistent local caching to the query-rewriting component."""

    def __init__(
        self,
        cache_path: Path,
        rewriter: QueryRewriter | None = None,
        model_name: str | None = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.rewriter = rewriter if rewriter is not None else QueryRewriter()
        self.model_name = model_name or settings.llm_model

        self.cache_hits = 0
        self.cache_misses = 0

        self.cache = self._load_cache()

    def _load_cache(self) -> dict[str, Any]:
        """Load existing cache entries or initialize an empty cache."""

        if not self.cache_path.exists():
            return {
                "version": CACHE_VERSION,
                "entries": {},
            }

        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Unable to read query cache: {self.cache_path}"
            ) from exc

        if (
            not isinstance(data, dict)
            or data.get("version") != CACHE_VERSION
            or not isinstance(data.get("entries"), dict)
        ):
            raise ValueError("Query cache has an unsupported or invalid structure.")

        return data

    def _cache_key(self, question: str) -> str:
        """Create a stable key for a question and rewriting model."""

        normalized_question = " ".join(question.split()).casefold()

        cache_identity = f"{CACHE_VERSION}\n{self.model_name}\n{normalized_question}"

        return hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()

    def _save_cache(self) -> None:
        """Persist cache entries using an atomic file replacement."""

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")

        try:
            temporary_path.write_text(
                json.dumps(self.cache, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            temporary_path.replace(self.cache_path)

        except OSError as exc:
            raise RuntimeError(
                f"Unable to save query cache: {self.cache_path}"
            ) from exc

    def rewrite(self, question: str) -> list[str]:
        """Return cached rewrites or generate and persist new ones."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        normalized_question = " ".join(question.split())
        key = self._cache_key(normalized_question)

        cached_entry = self.cache["entries"].get(key)

        if isinstance(cached_entry, dict):
            queries = cached_entry.get("queries")

            if (
                isinstance(queries, list)
                and len(queries) == 2
                and all(isinstance(query, str) and query.strip() for query in queries)
                and len({query.strip().casefold() for query in queries}) == 2
            ):
                self.cache_hits += 1
                return [query.strip() for query in queries]

        self.cache_misses += 1

        rewritten_queries = self.rewriter.rewrite(normalized_question)

        self.cache["entries"][key] = {
            "model": self.model_name,
            "question": normalized_question,
            "queries": rewritten_queries,
        }

        self._save_cache()

        return rewritten_queries
