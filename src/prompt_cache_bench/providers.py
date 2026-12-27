"""Optional live provider probes.

Live calls run only when the matching API key is present. Offline lint, sim,
optimize, and bench never invent live cache-hit numbers.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/responses"


def live_status() -> dict[str, Any]:
    return {
        "anthropic_key_present": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "openai_key_present": bool(os.environ.get("OPENAI_API_KEY")),
        "offline_note": (
            "Offline runs do not fabricate live provider cache statistics. "
            "Live probes run only when ANTHROPIC_API_KEY or OPENAI_API_KEY is set."
        ),
    }


def probe_live(provider: str = "all", timeout: float = 30.0) -> dict[str, Any]:
    status = live_status()
    results: dict[str, Any] = {"status": status, "probes": {}}
    targets = ["anthropic", "openai"] if provider == "all" else [provider]
    for name in targets:
        if name == "anthropic":
            results["probes"][name] = _probe_anthropic(timeout)
        elif name == "openai":
            results["probes"][name] = _probe_openai(timeout)
        elif name == "bedrock":
            results["probes"][name] = {
                "skipped": True,
                "reason": (
                    "Bedrock live probes are not implemented. Offline Bedrock "
                    "simulation does not call AWS APIs."
                ),
            }
        else:
            results["probes"][name] = {"skipped": True, "reason": f"unknown provider {name}"}
    return results


def _probe_anthropic(timeout: float) -> dict[str, Any]:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return {
            "skipped": True,
            "reason": "ANTHROPIC_API_KEY is not set; live Anthropic numbers were not collected",
        }
    body = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 16,
        "system": [
            {
                "type": "text",
                "text": _probe_prefix("anthropic"),
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [{"role": "user", "content": "Reply with the word pong."}],
    }
    first = _post_json(
        ANTHROPIC_URL,
        body,
        {
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        timeout,
    )
    second = _post_json(
        ANTHROPIC_URL,
        body,
        {
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        timeout,
    )
    return {"skipped": False, "first": first, "second": second}


def _probe_openai(timeout: float) -> dict[str, Any]:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return {
            "skipped": True,
            "reason": "OPENAI_API_KEY is not set; live OpenAI numbers were not collected",
        }
    body = {
        "model": "gpt-4.1",
        "input": [
            {"role": "developer", "content": _probe_prefix("openai")},
            {"role": "user", "content": "Reply with the word pong."},
        ],
    }
    headers = {
        "content-type": "application/json",
        "authorization": f"Bearer {key}",
    }
    first = _post_json(OPENAI_URL, body, headers, timeout)
    second = _post_json(OPENAI_URL, body, headers, timeout)
    return {"skipped": False, "first": first, "second": second}


def _probe_prefix(label: str) -> str:
    line = (
        f"{label} prompt-cache probe prefix. This paragraph is repeated to exceed "
        "the provider minimum cacheable length. "
    )
    return line * 80


def _post_json(
    url: str, body: dict[str, Any], headers: dict[str, str], timeout: float
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "status": exc.code, "error": detail}
    except urllib.error.URLError as exc:
        return {"ok": False, "error": str(exc.reason)}
    usage = payload.get("usage") or {}
    return {"ok": True, "usage": usage}
