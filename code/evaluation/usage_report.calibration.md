# Token usage report

This file is the single token-usage artifact required in `code.zip` as `evaluation/usage_report.md`. It contains **no API keys, credentials, or environment values**.

## Run that produced this report

- Output artifact: `eval_run_live_calibration.csv`
- Dataset split: `calibration`
- UTC start: 2026-10-06T19:46:44Z
- Evaluation requests processed: 10
- Local SHA-256 cache hits (no API call): 0

## Overall totals

- Provider: Anthropic
- Model names: claude-sonnet-4-6
- Model calls: 17
- Input tokens: 20234
- Output tokens: 1646
- Total tokens: 21880
- Average tokens per request: 2188.00
- Estimated total cost (USD): 0.085392
- Estimated cost per request (USD): 0.008539

## Per-model totals

| provider | model | calls | input tokens | output tokens | total tokens | purposes | estimated cost (USD) |
|---|---|---:|---:|---:|---:|---|---:|
| Anthropic | `claude-sonnet-4-6` | 17 | 20234 | 1646 | 21880 | explanation=16, vision=1 | 0.085392 |

Pricing used for `claude-sonnet-4-6`: $3.00/M input, $15.00/M output (Anthropic published list prices, global standard routing).

**Overall** — calls 17, tokens 21880, estimated cost $0.085392.

## Notes

- Money math is done by deterministic Python tools and is not billed as tokens.
- Vision (receipt OCR) and explanation synthesis are the only Anthropic calls.
- Average tokens per request uses evaluation requests in `output.csv`, not model-call count.
- Re-running the same images or plans hits an in-process SHA-256 cache and does not add API tokens.
