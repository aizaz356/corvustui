"""Long-term memory: ChromaDB vector store with a JSONL keyword fallback.

Chroma is used when it is installed and working.  If the embedding model
cannot be loaded (offline machine, missing model, incompatible version) the
store degrades transparently to a local JSONL keyword index so chat and
retrieval keep working.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from .config import MemoryCfg, home_dir

_WORD = re.compile(r"[A-Za-z0-9_]+")
_STOP = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "for", "to",
    "of", "in", "on", "at", "by", "with", "from", "is", "are", "was", "were",
    "be", "been", "it", "this", "that", "these", "those", "i", "you", "we",
    "they", "he", "she", "my", "your", "our", "their", "as", "not", "do",
    "does", "did", "can", "could", "should", "would", "will", "just", "how",
    "what", "why", "when", "where", "which", "who", "me", "please",
}


def _tokens(text: str) -> Counter:
    return Counter(
        word for word in (w.lower() for w in _WORD.findall(text)) if word not in _STOP
    )


def _clean_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (meta or {}).items():
        if isinstance(value, (str, int, float, bool)) and value is not None:
            out[str(key)] = value
        elif value is not None:
            out[str(key)] = str(value)
    return out


class MemoryStore:
    """Relevance-ranked long-term memory."""

    def __init__(
        self,
        path: Path | str | None = None,
        cfg: MemoryCfg | None = None,
    ) -> None:
        self.cfg = cfg or MemoryCfg()
        self.path = Path(path).expanduser() if path else home_dir() / "memory"
        self.path.mkdir(parents=True, exist_ok=True)
        self.file = self.path / "memory.jsonl"
        self.col: Any = None
        self.backend = "jsonl"
        self._seen: set[str] = set()
        self._load_seen()
        if self.cfg.enabled and self.cfg.backend in ("auto", "chroma"):
            self._init_chroma()

    # ------------------------------------------------------------------
    def _load_seen(self) -> None:
        if not self.file.is_file():
            return
        try:
            for line in self.file.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    text = json.loads(line).get("text", "")
                except json.JSONDecodeError:
                    continue
                self._seen.add(hashlib.sha1(text.encode()).hexdigest())
        except OSError:
            pass

    def _init_chroma(self) -> None:
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(self.path / "chroma"))
            self.col = client.get_or_create_collection(
                name="corvus_memory", metadata={"hnsw:space": "cosine"}
            )
            self.backend = "chroma"
        except Exception:  # noqa: BLE001 - fall back to JSONL
            self.col = None
            self.backend = "jsonl"

    def _fallback(self) -> None:
        self.col = None
        self.backend = "jsonl"

    # ------------------------------------------------------------------
    def add(self, text: str, meta: dict[str, Any] | None = None) -> bool:
        """Store a memory. Returns False for empty or duplicate text."""
        text = (text or "").strip()
        if not text or not self.cfg.enabled:
            return False
        digest = hashlib.sha1(text.encode()).hexdigest()
        if digest in self._seen:
            return False
        metadata = _clean_meta(meta or {"src": "chat"})
        metadata.setdefault("ts", time.time())
        if self.col is not None:
            try:
                self.col.add(ids=[uuid.uuid4().hex], documents=[text], metadatas=[metadata])
                self._seen.add(digest)
                return True
            except Exception:  # noqa: BLE001 - embeddings unavailable
                self._fallback()
        try:
            with self.file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"text": text, "meta": metadata}, ensure_ascii=False) + "\n")
            self._seen.add(digest)
            return True
        except OSError:
            return False

    def _jsonl_entries(self) -> list[dict[str, Any]]:
        if not self.file.is_file():
            return []
        entries = []
        for line in self.file.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and item.get("text"):
                entries.append(item)
        return entries

    def query(self, text: str, n: int | None = None) -> list[str]:
        text = (text or "").strip()
        if not text or not self.cfg.enabled:
            return []
        n = max(1, int(n or self.cfg.top_k))
        if self.col is not None:
            try:
                count = self.col.count()
                if count == 0:
                    return []
                result = self.col.query(query_texts=[text], n_results=min(n, count))
                documents = (result.get("documents") or [[]])[0]
                return [str(d) for d in documents if d]
            except Exception:  # noqa: BLE001
                self._fallback()
        entries = self._jsonl_entries()
        if not entries:
            return []
        query_tokens = _tokens(text)
        if not query_tokens:
            return [entry["text"] for entry in entries[-n:]]
        # Inverse document frequency makes rare terms count more.
        df: Counter = Counter()
        tokenised = [_tokens(entry["text"]) for entry in entries]
        for tokens in tokenised:
            df.update(tokens.keys())
        total = len(entries)
        scored: list[tuple[float, float, str]] = []
        for entry, tokens in zip(entries, tokenised, strict=True):
            score = 0.0
            for word, weight in query_tokens.items():
                if word in tokens:
                    idf = math.log((total + 1) / (df[word] + 1)) + 1
                    score += weight * tokens[word] * idf
            if score > 0:
                recency = float((entry.get("meta") or {}).get("ts", 0) or 0)
                scored.append((score, recency, str(entry["text"])))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [text for _, _, text in scored[:n]]

    def count(self) -> int:
        if self.col is not None:
            try:
                return int(self.col.count())
            except Exception:  # noqa: BLE001
                self._fallback()
        return len(self._jsonl_entries())

    def clear(self) -> None:
        if self.col is not None:
            try:
                existing = self.col.get()
                ids = existing.get("ids") or []
                if ids:
                    self.col.delete(ids=ids)
            except Exception:  # noqa: BLE001
                self._fallback()
        if self.file.is_file():
            self.file.unlink()
        self._seen.clear()

    def stats(self) -> str:
        return f"{self.count()} memories ({self.backend})"
