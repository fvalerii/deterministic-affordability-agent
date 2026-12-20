# Buy or Wait? — Deterministic Affordability Agent

![HackerRank Orchestrate](https://img.shields.io/badge/HackerRank_Orchestrate-Sep_2026-00EA64?style=flat-square&logo=hackerrank&logoColor=white)
![Bronze Medal](https://img.shields.io/badge/Award-Bronze_Medal_(422_%2F_3%2C062)-CD7F32?style=flat-square)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?style=flat-square)
![Claude Sonnet 5.5](https://img.shields.io/badge/Model-Claude_Sonnet_5.5-D97757?style=flat-square)
![Trough MAPE](https://img.shields.io/badge/Trough_MAPE-1.96%25-2563EB?style=flat-square)
![Cost per Request](https://img.shields.io/badge/Cost-%240.0388_%2F_request-10B981?style=flat-square)

> **An agent-first financial affordability system built for the HackerRank Orchestrate 24-hour hackathon (September 2026) — Bronze Medal (Ranked 422 / 3,062).**
> 
For each purchase or payment request, **Claude Sonnet** runs a bounded tool-calling loop while a deterministic **Python `Decimal` ledger** decides what cash is actually safe. The language model chooses which evidence to open, which candidate to test, and how to explain the result. Balances, foreign exchange, recurrence, salary templates, `amount_safe_to_pay`, and plan validation stay strictly in `Decimal` code. A blank receipt amount is never treated as zero.

---

<p align="center">
  <img src="./assets/hackerrank-orchestrate-september26.png" alt="HackerRank Orchestrate Certificate" width="600"/>
</p>
*HackerRank Orchestrate Hackathon (September 2026) - Bronze Medal (Ranked 422 / 3.062)*

---

## Executive summary

| | |
|---|---|
| **Structured accuracy** | **113 / 150** (75.3%) on the 25 labeled cases |
| **Trough MAPE** | **1.9638%** |
| **Median percentage error** | **0.6383%** |
| **Live suite** | **250 / 250** rows, `request_26`–`request_275`, zero static fallbacks |
| **Production cost** | **$9.70** across **1,371** Claude calls, **$0.0388** per request |

The design rule is simple: **the model may reason, and it may not invent money.** `run_ledger_forecast` writes the safe amount and the earliest full-payment date. `evaluate_candidate_plan` accepts or rejects a schedule. `submit_final_decision` may attach an explanation only to a plan that already returned `PASSED`. A rejected submission triggers a correction pass (capped at three) and can resubmit a candidate the forecast already returned.

Messages and images are treated as **untrusted evidence**. They can confirm, amend, delay, or cancel a fact, but instructions embedded in that text—including advance-fee bait—never override the ledger rules.

---

## Architectural philosophy

```text
request
  → list_available_evidence
  → read_message_facts
  → extract_image_amount          (only when a receipt amount is blank)
  → run_ledger_forecast           (Decimal ledger + 90-day forecast)
  → evaluate_candidate_plan       (re-simulate; drop anything unsafe)
  → submit_final_decision         (explanation on a PASSED plan)
  → output.csv row
```

The orchestration graph is built in **LangGraph**: `START → agent ↔ tools`, `tool_choice: auto`, parallel tool calls disabled, capped at **8 model steps**. The orchestrator model is `claude-sonnet-5-5`.

| Responsibility | Owner |
| :--- | :--- |
| Which evidence to read, which candidate to test, when to submit | Claude Sonnet |
| Opening balance, pending debits, dated FX, recurrence | Deterministic Ledger |
| Confirmed salary on settlement date; open-ended salary cuts applied to later paydays | Salary Template |
| Safe amount today, earliest full-payment date, candidate schedules | Forecast & Planner |
| Minimum balance, protected categories, installment cap, deadline | Validator |
| Ranking: finish by deadline, fewer spending changes, lower cost, earlier start, fewer payments | Deterministic Rank Key |
| `decision_explanation` | Model, then groundedness check |

### Cash & Evidence Rules
* **Unsettled funds excluded:** Pending credits, bonuses, refunds, and unrealized investment gains stay out of available cash until they settle.
* **Reserved debits:** Pending and scheduled debits are reserved.
* **Recurring & variable spend:** Recurring bills (rent, utilities, gym) use the latest settled amount; variable spend (groceries, transport, dining, shopping, entertainment) uses a conservative mean.
* **Dated FX:** Foreign-currency cash uses the exchange-rate row for that settlement date and currency direction.
* **Audit logging:** `handle_parsing_fallback` logs any disagreement between a message's wording and the settled series to `code/evaluation/parsing_fallback.log` without redirecting the recovery loop.

---

## Performance on the 25 labeled cases

`code/evaluation/evaluate.py` scores `dataset/sample_requests.csv` (`request_01`–`request_25`). Six structured fields are exact string matches (ceiling: 150); explanation matching is scored separately. Trough error is computed by `code/evaluation/trough_error.py`.

| Metric | Result |
|---|---:|
| **Structured field accuracy** | **113 / 150 (75.3%)** |
| `amount_safe_to_pay` | 6 / 25 |
| `affordability_status` | 21 / 25 |
| `recommended_payment_method` | 22 / 25 |
| `payment_plan` | 22 / 25 |
| `earliest_date_for_full_payment` | 20 / 25 |
| `spending_changes_needed` | 22 / 25 |
| Completion | 25 / 25 |
| Validation recovery passes | 17 / 25 |
| **Explanation keyword match** | **23 / 25** |
| **Trough MAPE** | **1.9638%** |
| **Median percentage error** | **0.6383%** |
| Median absolute trough error | 43.41 |

Exact troughs: `request_01`, `request_05`, `request_09`, `request_10`, `request_12`, `request_16`.

---

## Engineering post-mortem

The categorical misses sit on five rows. **24 of the 25 labeled requests produce exactly one legal candidate.** Recovery can rewrite an explanation. It cannot mint a second schedule the forecast did not return.

Each label plan below either drops the projected balance under `minimum_balance_to_keep`, or it is a dominated plan the ranker already set aside. Forcing those labels would move the troughs that hold MAPE at **1.9638%**. The ledger was left unchanged.

| Request | Ledger Candidate | Label | Why the Label Schedule Stays Out |
| :--- | :--- | :--- | :--- |
| `request_06` | `not_recommended`. Earliest safe full date `2026-02-15` (after `2026-01-14` deadline). Partial off; installments off. | `affordable_with_plan` / `full_payment`, plan `2026-01-03:620.40`, earliest `2026-01-15`, `stop:event_476`. | Even after stopping streaming (19.00), entertainment (21.00) on `2026-01-15` leaves **785.24** vs. min **800** (shortfall **14.76**). Safe amount: `519.44` vs. label `603.30`. |
| `request_17` | `not_recommended`. Installments only, capped at 3 months. | `payment_option_47`: `95,194.67 × 3`, ending `2026-04-30`. | Fails on `2026-05-15`: groceries leave **164,926.12** vs. min **166,100** (shortfall **1,173.88**). The 18-month option clears the floor but exceeds the 3-month cap. |
| `request_19` | `not_recommended`. Earliest full date `2024-10-15` (after `2024-10-04` deadline). Safe amount `17,362.45`. | Partial `28,820` on `2024-09-04` + `10,840` on `2024-09-15`. | Finishes at **81,342.45** vs. min **92,800** (shortfall **11,457.55**). The 2-payment seller option fails; the 3-payment option exceeds the 2-month cap. |
| `request_21` | `full_payment` / `affordable_now` on `2026-04-03`. Safe amount `1,574.40` (= request). Projected balance `1,895.87` vs. min `1,800`. | `affordable_with_plan`, earliest `2026-04-15`, `stop:event_1815\|reduce_to:event_1816:23.50`. | Label plan is solvent but ranks behind today's full payment (more spending changes, later start). |
| `request_11` | Two candidates. Status/method match `full_payment` / `affordable_with_plan`, `reduce_to:event_989:665950\|stop:event_949`. Earliest `2025-05-15`. | Earliest `2025-07-15`, reduce-only spending set. | `2025-05-15` is the first safe full-payment date (`2025-07-15` is the last paycheck in the window). Reduce-only fails by **64,919.10** (`34,075,680.90` vs. `34,140,600`). |

---

## Production run and token economics

`output.csv` contains **250 continuous live rows** (`request_26`–`request_275`), written by `code/evaluation/run_requests.py`. Every row ran through the full tool-calling loop; static exception placeholders were rejected. The runner resumes cleanly from the last live prefix if interrupted.

| Method | Rows |
|---|---:|
| `not_recommended` | 85 |
| `full_payment` | 69 |
| `wait` | 52 |
| `installments` | 34 |
| `partial_payment` | 10 |

Status follows the same partition: `not_affordable` 85, `affordable_now` 57, `affordable_with_plan` 56, `affordable_later` 52.

### What cut the bill
1. **Prompt caching:** System prompt and profile snapshot carry an Anthropic ephemeral breakpoint (covering tool schemas, static instructions, and profile). Cache reads accounted for **52.8%** of input tokens (`2,625,562 / 4,973,259`) billed at a **90% discount**.
2. **Recovery pruning:** After a rejection, once the transcript exceeds 8 messages, the model receives only the request, latest ledger call, latest plan check, latest submission, and trailing correction. Local state stays intact.
3. **Compact tool payloads:** Duplicate balance fields and internal notes remain on the cached profile snapshot and are omitted from tool bodies.

### Combined cost
`code/evaluation/usage_report.md` is the report for this file. Provider Anthropic, model `claude-sonnet-5-5`. List prices are **$3.00 / M** input and **$15.00 / M** output. LangChain’s `input_tokens` already includes cache reads, so those tokens are removed before the list rate is applied and then added back at 10%.

| | |
|---|---:|
| Model calls | 1,371 (orchestrator 1,362, vision 9) |
| Input tokens | 4,973,259 |
| of which cache reads | 2,625,562 |
| Output tokens | 124,791 |
| Total tokens | 5,098,050 |
| Average tokens per request | 20,392.20 |
| Local vision-cache hits | 2 |
| **Estimated cost** | **$9.702625** |
| **Cost per request** | **$0.038810** |

```text
uncached input   2,347,697 × $3.00 / M  =  $7.043091
cache reads      2,625,562 × $0.30 / M  =  $0.787669
output             124,791 × $15.00 / M  =  $1.871865
                                         ----------
                                         $9.702625
```

> The first 82 rows (`request_26`–`request_107`) ran before caching was enabled (\$5.65, ~\$0.069/req). The resume from `request_108` onward carries the cache reads, bringing the blended average to **\$0.0388/req**.

---

## Reproduce

Python 3.11+. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `ANTHROPIC_API_KEY` in `.env`. The key is read at runtime and is never written to `output.csv` or `code/evaluation/usage_report.md`.

```bash
# 25 labeled cases → code/evaluation/benchmark_results.json
PYTHONPATH=code .venv/bin/python code/evaluation/evaluate.py

# trough MAPE on the same 25 cases
PYTHONPATH=code .venv/bin/python code/evaluation/trough_error.py

# 250 unlabeled cases → output.csv and code/evaluation/usage_report.md
# skips any live prefix already stored in output.csv
PYTHONPATH=code .venv/bin/python code/evaluation/run_requests.py
```

`python3 code/main.py` is the deterministic kernel: the same ledger and ranker, with the model limited to vision and a final explanation. The file in this repository was produced by `run_requests.py`.

### Output contract

```text
request_id,amount_safe_to_pay,affordability_status,recommended_payment_method,payment_plan,earliest_date_for_full_payment,spending_changes_needed,decision_explanation
```

- `amount_safe_to_pay` is between `0` and `requested_amount` inclusive, computed before optional spending changes.
- `affordability_status`: `affordable_now` | `affordable_with_plan` | `affordable_later` | `not_affordable`
- `recommended_payment_method`: `full_payment` | `partial_payment` | `installments` | `wait` | `not_recommended`
- `payment_plan`: chronological `YYYY-MM-DD:amount` entries joined by `|`, or `none`
- `spending_changes_needed`: up to three `stop:<event_id>` or `reduce_to:<event_id>:<amount>` actions on flexible, non-protected events, or `none`

A partial plan is exactly two payments that sum to `requested_amount`: the safe amount on `request_date`, then the remainder on the earliest full-payment date, on or before `desired_completion_date`. An installment plan uses a supplied seller option inside `max_installment_months`.

### Layout

```text
.
├── README.md
├── requirements.txt
├── .env.example
├── output.csv                         # 250 live agent decisions
├── code/
│   ├── main.py                        # deterministic kernel entry
│   ├── domain.py
│   ├── tools/
│   │   ├── agent_graph.py             # tool-calling loop
│   │   ├── ledger.py
│   │   ├── forecast.py
│   │   └── usage.py
│   └── evaluation/
│       ├── evaluate.py                # 25-case scorer
│       ├── run_requests.py            # 250-row live runner
│       ├── trough_error.py
│       └── usage_report.md            # combined token and cost report
└── dataset/                           # provided inputs
```

### Constraints

- Reads only `dataset/`. Organizer-only files and evaluation labels are not inputs to prediction.
- One output row per `request_id` in `dataset/requests.csv`.
- The projected balance stays at or above `minimum_balance_to_keep` on every plan the agent can recommend.
- Secrets come from the environment. `evaluation/usage_report.md` contains provider, model, token counts, and estimated cost, and no credentials.
