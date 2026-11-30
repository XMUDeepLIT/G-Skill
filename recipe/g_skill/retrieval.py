"""Shared BM25 primitives for graph-derived skill retrieval."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Tuple


BM25_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _text(value: Any) -> str:
    return " ".join(str(value).split())


def _as_bool(value: Any) -> bool:
    if hasattr(value, "item"):
        value = value.item()
    return bool(value)


class _BM25Index:
    def __init__(
        self,
        documents: Mapping[str, str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.document_count = len(documents)
        self.document_lengths: Dict[str, int] = {}
        self.total_document_length = 0
        term_frequencies: Dict[str, Dict[str, int]] = {}
        document_frequencies: Dict[str, int] = defaultdict(int)

        for document_id, document in documents.items():
            tokens = BM25_TOKEN_PATTERN.findall(document.lower())
            self.document_lengths[document_id] = len(tokens)
            self.total_document_length += len(tokens)
            frequencies: Dict[str, int] = defaultdict(int)
            for token in tokens:
                frequencies[token] += 1
            term_frequencies[document_id] = dict(frequencies)
            for token in frequencies:
                document_frequencies[token] += 1

        self.document_frequencies = dict(document_frequencies)
        self.postings: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        for document_id, frequencies in term_frequencies.items():
            for token, frequency in frequencies.items():
                self.postings[token].append((document_id, frequency))

    def score_with_query_document(
        self, query: str
    ) -> Tuple[Dict[str, float], float]:
        query_tokens = BM25_TOKEN_PATTERN.findall(query.lower())
        if not self.document_count or not query_tokens:
            return {}, 0.0

        query_frequencies: Dict[str, int] = defaultdict(int)
        for token in query_tokens:
            query_frequencies[token] += 1
        document_count = self.document_count + 1
        average_length = (
            self.total_document_length + len(query_tokens)
        ) / document_count
        scores: Dict[str, float] = defaultdict(float)
        self_score = 0.0

        for token, query_frequency in query_frequencies.items():
            frequency = self.document_frequencies.get(token, 0) + 1
            idf = math.log1p(
                (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            query_denominator = query_frequency + self.k1 * (
                1.0 - self.b + self.b * len(query_tokens) / average_length
            )
            self_score += (
                idf * query_frequency * (self.k1 + 1.0) / query_denominator
            )
            for document_id, term_frequency in self.postings.get(token, ()):
                denominator = term_frequency + self.k1 * (
                    1.0
                    - self.b
                    + self.b
                    * self.document_lengths[document_id]
                    / average_length
                )
                scores[document_id] += (
                    idf * term_frequency * (self.k1 + 1.0) / denominator
                )
        return dict(scores), self_score


@dataclass(frozen=True)
class TaskSkillSelection:
    skill_id: str
    payload: Dict[str, str]
    similarity: float
