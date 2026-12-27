"""Deterministic token estimator used by offline lint, sim, and optimize.

The estimator is not a provider tokenizer. It splits on Unicode word and
punctuation boundaries, then takes the larger of that count and a 4-character
estimate. Relative prefix lengths stay stable across runs.
"""

from __future__ import annotations

import re

_PIECE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    pieces = _PIECE.findall(text)
    char_est = (len(text) + 3) // 4
    return max(len(pieces), char_est, 1)
