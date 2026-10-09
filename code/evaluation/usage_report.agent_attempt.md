# Token usage report

This file is the single token-usage artifact required in `code.zip` as `evaluation/usage_report.md`. It contains **no API keys, credentials, or environment values**.

## Run that produced this report

- Output artifact: `output.csv`
- Dataset split: `eval`
- UTC start: 2026-10-09T17:06:14Z
- Evaluation requests processed: 250
- Local SHA-256 cache hits (no API call): 0

## Overall totals

- Provider: Anthropic
- Model names: claude-sonnet-5-5
- Model calls: 77
- Input tokens: 273139
- Output tokens: 7508
- Total tokens: 280647
- Average tokens per request: 1122.59
- Estimated total cost (USD): 0.932037
- Estimated cost per request (USD): 0.003728

## Per-model totals

| provider | model | calls | input tokens | output tokens | total tokens | purposes | estimated cost (USD) |
|---|---|---:|---:|---:|---:|---|---:|
| Anthropic | `claude-sonnet-5-5` | 77 | 273139 | 7508 | 280647 | orchestrator=75, vision=2 | 0.932037 |

Pricing used for `claude-sonnet-5-5`: $3.00/M input, $15.00/M output (Anthropic published list prices, global standard routing).

**Overall** — calls 77, tokens 280647, estimated cost $0.932037.

## Notes

- Money math is done by deterministic Python tools and is not billed as tokens.
- Orchestrator turns, vision, and message parsing are Anthropic calls. Ledger, forecast, and plan checks stay in local Python.
- Average tokens per request uses evaluation requests in `output.csv`, not model-call count.
- Re-running the same images or plans hits an in-process SHA-256 cache and does not add API tokens.
