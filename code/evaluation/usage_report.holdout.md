# Token usage report

This file is the single token-usage artifact required in `code.zip` as `evaluation/usage_report.md`. It contains **no API keys, credentials, or environment values**.

## Run that produced this report

- Output artifact: `eval_run_live_holdout.csv`
- Dataset split: `holdout`
- UTC start: 2026-10-06T19:47:32Z
- Evaluation requests processed: 15
- Local SHA-256 cache hits (no API call): 0

## Overall totals

- Provider: Anthropic
- Model names: claude-sonnet-4-6
- Model calls: 27
- Input tokens: 33502
- Output tokens: 2346
- Total tokens: 35848
- Average tokens per request: 2389.87
- Estimated total cost (USD): 0.135696
- Estimated cost per request (USD): 0.009046

## Per-model totals

| provider | model | calls | input tokens | output tokens | total tokens | purposes | estimated cost (USD) |
|---|---|---:|---:|---:|---:|---|---:|
| Anthropic | `claude-sonnet-4-6` | 27 | 33502 | 2346 | 35848 | explanation=23, vision=4 | 0.135696 |

Pricing used for `claude-sonnet-4-6`: $3.00/M input, $15.00/M output (Anthropic published list prices, global standard routing).

**Overall** — calls 27, tokens 35848, estimated cost $0.135696.

## Notes

- Money math is done by deterministic Python tools and is not billed as tokens.
- Vision (receipt OCR) and explanation synthesis are the only Anthropic calls.
- Average tokens per request uses evaluation requests in `output.csv`, not model-call count.
- Re-running the same images or plans hits an in-process SHA-256 cache and does not add API tokens.
