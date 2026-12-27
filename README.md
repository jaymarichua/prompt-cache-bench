# prompt-cache-bench

`prompt-cache-bench` lints, simulates, optimises, and benchmarks prompt-cache
layout for multi-turn agent traces. It targets Anthropic Messages, OpenAI
Responses, and Amazon Bedrock agent workflows.

The core tools run offline. They use a deterministic token estimator and a
prefix-cache model. They do not call provider APIs. Optional live probes run
only when the matching API key is present.

## Install

Python 3.10 or later is required. The runtime package has no third-party
dependencies.

```
python3 -m pip install -e .
```

Development extras install `pytest` and `ruff`:

```
python3 -m pip install -e ".[dev]"
```

## Quickstart

```
prompt-cache-bench lint traces/coding_agent_buggy_prefix.json --fail-on-error
prompt-cache-bench sim traces/coding_agent_clean.json --provider all
prompt-cache-bench optimize traces/rag_analyst_volatile_order.json --provider anthropic --out /tmp/optimised.json
prompt-cache-bench bench
```

The same commands work as `python3 -m prompt_cache_bench`.

## Trace format

A trace is a JSON object with a `turns` array. Each turn may contain
`offset_seconds`, `system`, `tools`, and `messages`. System and message
content may be a string or an array of blocks. A block may set
`cache_control`, `cachePoint`, or `prompt_cache_breakpoint`. Optional
`stability` values are `static`, `session`, and `dynamic`.

Render order in the simulator is tools, then system, then messages. That
matches the Anthropic and Bedrock prefix order used by this package.

Token counts are estimates. The estimator splits on Unicode word and
punctuation boundaries and also applies a four-character count. It is not a
provider tokenizer. Use the numbers to compare layouts, not to predict an
invoice.

## CLI

### lint

```
prompt-cache-bench lint TRACE [--json] [--fail-on-error] [--provider anthropic|openai|bedrock]
```

The prefix stability linter reports these rules:

| Rule | Meaning |
| --- | --- |
| `VOLATILE_SYSTEM_PREFIX` | Timestamp, ISO date, UUID, request id, or nonce in the system prompt or early static prefix |
| `UNSTABLE_TOOL_ORDER` | Tool definitions reordered or mutated between turns |
| `DYNAMIC_BEFORE_STATIC` | Per-turn dynamic content placed ahead of a large static block |
| `MID_CONVERSATION_SYSTEM_MUTATION` | System prompt changed after the first turn |
| `BREAKPOINT_BELOW_THRESHOLD` | Explicit cache breakpoint below the provider minimum |
| `EXCESS_BREAKPOINTS` | More than four explicit cache breakpoints on one request |

`--fail-on-error` exits 1 when any finding has severity `error`.

### sim

```
prompt-cache-bench sim TRACE --provider anthropic|openai|bedrock|all [--json] [--markdown]
```

The simulator reports cache-read, cache-write, and uncached input tokens,
reference-rate dollar cost with and without caching, cache-hit ratio, and an
estimated TTFT speedup. The TTFT figure is derived from the token mix. It is
not a measured latency.

### optimize

```
prompt-cache-bench optimize TRACE --provider anthropic|openai|bedrock [--out FILE] [--json]
```

The optimiser sorts tool definitions by name, restores a stable tool list and
system prompt, moves volatile system lines to a trailing turn note, hoists
static blocks ahead of dynamic blocks, and places cache breakpoints at
reusable prefix boundaries. It respects the four-breakpoint limit and the
provider minimum token threshold.

### bench

```
prompt-cache-bench bench [--json] [--min-hit-rate RATE] [--live]
```

The built-in suite runs lint, simulation, and optimisation for six traces and
three providers. `--min-hit-rate` fails when the mean post-optimisation hit
rate is below `RATE`.

### live

```
prompt-cache-bench live [--provider anthropic|openai|bedrock|all] [--json]
```

Live probes send two identical requests and print the returned usage object.
If `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is unset, the probe is skipped.
Offline commands never invent live cache statistics. Bedrock live probes are
not implemented.

## Provider differences

Prompt caching is a prefix match. A change at byte N invalidates every cached
prefix that includes byte N.

Anthropic Messages writes a cache entry only at an explicit `cache_control`
breakpoint, or at the automatic breakpoint when top-level `cache_control` is
set. A request may use at most four breakpoints. The default lifetime is five
minutes and is refreshed on a hit. A one-hour lifetime is available at a
higher write rate. For Claude Sonnet 4.6 the minimum cacheable prefix is 1024
tokens. A breakpoint below that minimum is ignored. Cache reads look back
across a limited window of earlier blocks for a prefix that a prior request
already wrote.

OpenAI Responses, as modelled here for GPT-4.1, caches eligible prefixes
automatically. No breakpoint is required. The minimum modelled prefix is 1024
tokens. The simulator uses a ten-minute sliding inactivity window, which sits
inside the documented five-to-ten-minute in-memory retention range. A hit
refreshes the window. GPT-4.1 list prices publish a cached-input rate and do
not publish a separate write premium. Later OpenAI models add explicit
breakpoints and write rates. Those later rates are not the reference card
used by this package.

Amazon Bedrock explicit caching for Claude models uses cache checkpoints in
tools, system, or messages. Checkpoints are evaluated in that order. The
minimum is cumulative across the prefix. Claude Sonnet 4.6 on Bedrock uses a
1024-token minimum, at most four checkpoints, and a five-minute default TTL
that refreshes on a hit. Some Bedrock models also support a one-hour TTL.
Requests without checkpoints are not treated as cached by this simulator.

The three providers therefore differ in three practical ways: whether a
breakpoint is required, how long an entry lives, and whether a write carries
a premium over the base input rate.

## Reference prices

`src/prompt_cache_bench/pricing.py` stores public list prices as reference
rates in USD per million tokens:

| Provider | Model | Input | 5m write | 1h write | Cache read |
| --- | --- | --- | --- | --- | --- |
| Anthropic | `claude-sonnet-4-6` | 3.00 | 3.75 | 6.00 | 0.30 |
| OpenAI | `gpt-4.1` | 2.00 | 2.00 | 2.00 | 0.50 |
| Bedrock | `anthropic.claude-sonnet-4-6` | 3.00 | 3.75 | 6.00 | 0.30 |

These constants are for offline comparison. They are not quotes. Provider
price pages change. Confirm current rates before using the figures for
budgeting.

## Built-in traces

The suite ships six traces under `traces/`:

- `coding_agent_buggy_prefix.json`: timestamp and request id in the system prompt, tools reordered each turn
- `coding_agent_clean.json`: stable system prefix, stable tools, breakpoint after the system prompt
- `appsec_pr_reviewer.json`: static review rubric ahead of the per-turn diff
- `rag_analyst_volatile_order.json`: retrieved chunks placed ahead of the static handbook
- `long_horizon_tool_loop.json`: eight-turn tool loop with a stable system prefix
- `multi_turn_ttl_expiry.json`: a later turn starts after the five-minute Anthropic and Bedrock TTL

## Captured bench output

The following table is the offline output of `prompt-cache-bench bench` from
this tree. Costs use the reference rates above.

```
trace                       provider   lint  hit_before  hit_after  usd_before  usd_after
--------------------------  ---------  ----  ----------  ---------  ----------  ---------
coding_agent_buggy_prefix   anthropic  10    0.000       0.744      0.061806    0.019451
coding_agent_buggy_prefix   openai     10    0.000       0.744      0.032982    0.014606
coding_agent_buggy_prefix   bedrock    10    0.000       0.744      0.061806    0.019451
coding_agent_clean          anthropic  0     0.741       0.746      0.020293    0.020132
coding_agent_clean          openai     0     0.748       0.748      0.015047    0.015047
coding_agent_clean          bedrock    0     0.741       0.746      0.020293    0.020132
appsec_pr_reviewer          anthropic  0     0.664       0.664      0.028664    0.028664
appsec_pr_reviewer          openai     0     0.664       0.664      0.019763    0.019763
appsec_pr_reviewer          bedrock    0     0.664       0.664      0.028664    0.028664
rag_analyst_volatile_order  anthropic  3     0.378       0.664      0.051217    0.030493
rag_analyst_volatile_order  openai     3     0.378       0.664      0.030002    0.021023
rag_analyst_volatile_order  bedrock    3     0.378       0.664      0.051217    0.030493
long_horizon_tool_loop      anthropic  0     0.833       0.869      0.028388    0.025419
long_horizon_tool_loop      openai     0     0.870       0.870      0.023533    0.023533
long_horizon_tool_loop      bedrock    0     0.833       0.869      0.028388    0.025419
multi_turn_ttl_expiry       anthropic  0     0.595       0.597      0.033430    0.033348
multi_turn_ttl_expiry       openai     0     0.799       0.799      0.015851    0.015851
multi_turn_ttl_expiry       bedrock    0     0.595       0.597      0.033430    0.033348
mean_hit_after 0.725
```

On the TTL trace, Anthropic and Bedrock miss the turn that starts 480 seconds
after the first request. OpenAI still hits that turn because the modelled
sliding window is ten minutes.

## Tests

```
ruff check src tests
pytest
prompt-cache-bench bench
```

## License

Apache License 2.0. See `LICENSE`.
