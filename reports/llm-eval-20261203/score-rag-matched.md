| Measure | qwen3:8b · grounded · retrieved | qwen3:8b · grounded · full | llama3.1:8b · grounded · retrieved | llama3.1:8b · grounded · full |
|---|---:|---:|---:|---:|
| Cases completed / failed closed | 290 / 0 | 290 / 30 | 290 / 0 | 290 / 30 |
| First answer passed every check | 100.0% | 90.6% | 100.0% | 90.6% |
| Cases where first label disagreed with rules | 0.0% | 0.0% | 0.0% | 0.0% |
| Cases with invented model or citation ID | 0.0% | 0.0% | 0.0% | 0.0% |
| Malformed output events | 0 | 0 | 0 | 0 |
| Cited a line naming the changed column (when SQL names it) | 100.0% | 75.9% | 97.3% | 67.1% |
| Citation overlaps rules engine (non-compatible findings) | 87.8% | 78.3% | 92.6% | 80.4% |
| Findings with unverifiable quoted names in prose | 1.2% | 0.9% | 0.5% | 0.5% |
| Findings claiming column unused though SQL names it | 8.4% | 10.0% | 3.8% | 5.8% |
| Findings claiming column unused though rules found a dependency | 0.9% | 1.2% | 2.3% | 6.4% |
| Latency p50 / p95, completed (s) | 11.133 / 29.15 | 17.379 / 43.549 | 9.786 / 21.609 | 14.285 / 36.046 |
| Guarded app success rate | 90.3% | 84.4% | 90.3% | 84.4% |
| Median input / output tokens, completed | 1903.0 / 235.0 | 2642.0 / 242.0 | 1696.5 / 192.0 | 2423.5 / 187.5 |
| Failure codes | none | ContextBudgetError:INVESTIGATION_FAILED 30 | none | ContextBudgetError:INVESTIGATION_FAILED 30 |
