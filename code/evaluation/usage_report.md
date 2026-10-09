# Token usage report

This file is the single token-usage artifact required in `code.zip` as `evaluation/usage_report.md`. It contains **no API keys, credentials, or environment values**.

## Run that produced this report

- Output artifact: `output.csv`
- Dataset split: `eval`
- UTC start: 2026-10-09T17:32:58Z
- Evaluation requests processed: 250
- Local SHA-256 cache hits (no API call): 2

## Overall totals

- Provider: Anthropic
- Model names: claude-sonnet-5-5
- Model calls: 1371
- Input tokens: 4973259
- Output tokens: 124791
- Cache creation tokens: 0
- Cache read tokens: 2625562
- Total tokens: 5098050
- Average tokens per request: 20392.20
- Estimated total cost (USD): 9.702625
- Estimated cost per request (USD): 0.038810

## Per-model totals

| provider | model | calls | input tokens | output tokens | total tokens | purposes | estimated cost (USD) |
|---|---|---:|---:|---:|---:|---|---:|
| Anthropic | `claude-sonnet-5-5` | 1371 | 4973259 | 124791 | 5098050 | orchestrator=1362, vision=9 | 9.702625 |

Pricing used for `claude-sonnet-5-5`: $3.00/M input, $15.00/M output (Anthropic published list prices, global standard routing).

**Overall** — calls 1371, tokens 5098050, estimated cost $9.702625.

## Notes

- Money math is done by deterministic Python tools and is not billed as tokens.
- Prompt-cache reads are priced at 10% of the input rate and cache writes at 125%. Uncached input tokens stay at the list rate.
- Orchestrator turns, vision, and message parsing are Anthropic calls. Ledger, forecast, and plan checks stay in local Python.
- Average tokens per request uses evaluation requests in `output.csv`, not model-call count.
- Re-running the same images or plans hits an in-process SHA-256 cache and does not add API tokens.
