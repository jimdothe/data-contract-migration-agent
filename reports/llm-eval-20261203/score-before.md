| Measure | qwen3:8b · workflow · retrieved | llama3.1:8b · workflow · retrieved |
|---|---:|---:|
| Cases completed / failed closed | 202 / 118 | 167 / 153 |
| First answer passed every check | 53.8% | 45.0% |
| Cases where first label disagreed with rules | 4.4% | 2.8% |
| Cases with invented model or citation ID | 11.2% | 1.2% |
| Malformed output events | 85 | 25 |
| Cited a line naming the changed column (when SQL names it) | 98.3% | 97.5% |
| Citation overlaps rules engine (non-compatible findings) | 90.7% | 100.0% |
| Findings with unverifiable quoted names in prose | 0.0% | 0.0% |
| Findings claiming column unused though SQL names it | 2.6% | 0.0% |
| Latency p50 / p95, completed (s) | 14.229 / 26.579 | 16.966 / 41.726 |
| Guarded app success rate | 60.3% | 48.1% |
| Median input / output tokens, completed | 2474.0 / 327.5 | 13054 / 342 |
| Failure codes | BudgetExceeded:INVESTIGATION_FAILED 6, ContextBudgetError:INVESTIGATION_FAILED 32, ValueError:INVESTIGATION_FAILED 80 | BudgetExceeded:INVESTIGATION_FAILED 5, ContextBudgetError:INVESTIGATION_FAILED 32, ProviderError:CONTEXT_LIMIT 30, ProviderError:INCOMPLETE_RESPONSE 42, ProviderError:REQUEST_FAILED 1, ValueError:INVESTIGATION_FAILED 43 |
