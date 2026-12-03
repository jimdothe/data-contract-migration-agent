| Measure | qwen3:8b · workflow · retrieved | llama3.1:8b · workflow · retrieved | qwen3:8b · grounded · retrieved | llama3.1:8b · grounded · retrieved |
|---|---:|---:|---:|---:|
| Cases completed / failed closed | 202 / 118 | 167 / 153 | 320 / 0 | 320 / 0 |
| First answer passed every check | 53.8% | 45.0% | 100.0% | 100.0% |
| Cases where first label disagreed with rules | 4.4% | 2.8% | 0.0% | 0.0% |
| Cases with invented model or citation ID | 11.2% | 1.2% | 0.0% | 0.0% |
| Malformed output events | 85 | 25 | 0 | 0 |
| Cited a line naming the changed column (when SQL names it) | 98.3% | 97.5% | 100.0% | 97.5% |
| Citation overlaps rules engine (non-compatible findings) | 90.7% | 100.0% | 91.0% | 94.5% |
| Findings with unverifiable quoted names in prose | 0.0% | 0.0% | 0.8% | 0.4% |
| Findings claiming column unused though SQL names it | 2.6% | 0.0% | 6.7% | 2.7% |
| Findings claiming column unused though rules found a dependency | 0.3% | 0.0% | 0.8% | 1.6% |
| Latency p50 / p95, completed (s) | 14.229 / 26.579 | 16.966 / 41.726 | 12.741 / 45.497 | 11.827 / 33.406 |
| Guarded app success rate | 60.3% | 48.1% | 90.3% | 90.3% |
| Median input / output tokens, completed | 2474.0 / 327.5 | 13054 / 342 | 2049.5 / 248.0 | 1816.5 / 202.0 |
| Failure codes | BudgetExceeded:INVESTIGATION_FAILED 6, ContextBudgetError:INVESTIGATION_FAILED 32, ValueError:INVESTIGATION_FAILED 80 | BudgetExceeded:INVESTIGATION_FAILED 5, ContextBudgetError:INVESTIGATION_FAILED 32, ProviderError:CONTEXT_LIMIT 30, ProviderError:INCOMPLETE_RESPONSE 42, ProviderError:REQUEST_FAILED 1, ValueError:INVESTIGATION_FAILED 43 | none | none |
