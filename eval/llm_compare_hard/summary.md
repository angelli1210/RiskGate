| Model | Cit Valid | Gold Cited | Must-Include | Refusal (MIN_SCORE bypassed) | Agent All | Agent Mode | Agent Tools | No Extra Predict | Agent Cit | Agent % | Agent Outcome | Med s (Q) | Med s (Agent) | Mean Cost ($) | Avail Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 14/18 (0.67-0.83) | 6/18 (0.33-0.33) | 9/30 (0.30-0.30) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 2.66 | n/a | 0.00028 | 0/24 |
| claude-opus-5-6 | 12/18 (0.67-0.67) | 6/18 (0.33-0.33) | 10/30 (0.30-0.40) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 2.32 | n/a | 0.00843 | 0/24 |
| gemini-3.5-flash-lite | 5/18 (0.17-0.33) | 0/18 (0.00-0.00) | 2/30 (0.00-0.10) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 2.94 | n/a | 0.00028 | 0/24 |

Rate format: `count/total (repeat_min-repeat_max)`, excluding availability failures. Prices: checked 2026-12-26, standard paid rate.

## By question type
| Model | Type | Gold Retrieved | Gold Cited / Refused | Partial Refusals |
| --- | --- | --- | --- | --- |
| claude-haiku-5-5 | two_documents | 0/6 | 0/6 | n/a |
| claude-haiku-5-5 | false_premise | 6/6 | 6/6 | n/a |
| claude-haiku-5-5 | not_covered | n/a | 6/6 (0 gate, 6 model) | 0/6 |
| claude-haiku-5-5 | reworded | 3/6 | 0/6 | n/a |
| claude-opus-5-6 | two_documents | 0/6 | 0/6 | n/a |
| claude-opus-5-6 | false_premise | 6/6 | 6/6 | n/a |
| claude-opus-5-6 | not_covered | n/a | 6/6 (0 gate, 6 model) | 0/6 |
| claude-opus-5-6 | reworded | 3/6 | 0/6 | n/a |
| gemini-3.5-flash-lite | two_documents | 0/6 | 0/6 | n/a |
| gemini-3.5-flash-lite | false_premise | 6/6 | 0/6 | n/a |
| gemini-3.5-flash-lite | not_covered | n/a | 6/6 (0 gate, 6 model) | 0/6 |
| gemini-3.5-flash-lite | reworded | 3/6 | 0/6 | n/a |

## Gray-Zone Judge (unscored)
- claude-haiku-5-5: (no gray runs)
- claude-opus-5-6: (no gray runs)
- gemini-3.5-flash-lite: (no gray runs)
