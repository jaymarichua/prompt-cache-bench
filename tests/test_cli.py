from __future__ import annotations

import json
from pathlib import Path

from prompt_cache_bench.cli import main


def test_lint_json_and_fail_on_error(capsys):
    code = main(["lint", "traces/coding_agent_clean.json", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_count"] == 0

    code = main(["lint", "traces/coding_agent_buggy_prefix.json", "--fail-on-error"])
    assert code == 1


def test_lint_clean_does_not_fail(capsys):
    code = main(["lint", "traces/coding_agent_clean.json", "--fail-on-error"])
    assert code == 0
    assert "no prefix-stability findings" in capsys.readouterr().out


def test_sim_json_and_markdown(capsys):
    code = main(["sim", "traces/coding_agent_clean.json", "--provider", "all", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert {item["provider"] for item in payload} == {"anthropic", "openai", "bedrock"}

    code = main(
        ["sim", "traces/coding_agent_clean.json", "--provider", "anthropic", "--markdown"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "| provider |" in out


def test_optimize_writes_out(tmp_path: Path, capsys):
    out = tmp_path / "optimised.json"
    code = main(
        [
            "optimize",
            "traces/coding_agent_buggy_prefix.json",
            "--provider",
            "anthropic",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert out.is_file()
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["turns"]
    assert "hit rate" in capsys.readouterr().out


def test_bench_and_min_hit_rate_gate(capsys):
    code = main(["bench"])
    assert code == 0
    out = capsys.readouterr().out
    assert "mean_hit_after" in out
    assert "coding_agent_clean" in out

    code = main(["bench", "--min-hit-rate", "0.99"])
    assert code == 1


def test_live_without_keys_does_not_fabricate(capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = main(["live", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["probes"]["anthropic"]["skipped"] is True
    assert payload["probes"]["openai"]["skipped"] is True
    assert "not collected" in payload["probes"]["anthropic"]["reason"]
    assert payload["status"]["anthropic_key_present"] is False
    assert payload["status"]["openai_key_present"] is False


def test_module_entrypoint():
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-m", "prompt_cache_bench", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "prompt-cache-bench" in completed.stdout
