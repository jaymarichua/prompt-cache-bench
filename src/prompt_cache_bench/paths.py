"""Locate built-in traces shipped with the repository or package."""

from __future__ import annotations

import os
from pathlib import Path

TRACE_NAMES = (
    "coding_agent_buggy_prefix.json",
    "coding_agent_clean.json",
    "appsec_pr_reviewer.json",
    "rag_analyst_volatile_order.json",
    "long_horizon_tool_loop.json",
    "multi_turn_ttl_expiry.json",
)


def builtin_trace_dir() -> Path:
    env = os.environ.get("PROMPT_CACHE_BENCH_TRACES")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve()
    candidates.extend(
        [
            here.parent / "data" / "traces",
            here.parent / "traces",
            Path.cwd() / "traces",
            here.parents[2] / "traces",
        ]
    )
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / name).is_file() for name in TRACE_NAMES):
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"built-in traces not found; searched: {searched}")


def builtin_trace_paths() -> list[Path]:
    directory = builtin_trace_dir()
    return [directory / name for name in TRACE_NAMES]
