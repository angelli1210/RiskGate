| Model | Cit Valid | Gold Cited | Must-Include | Refusal (MIN_SCORE bypassed) | Agent All | Agent Mode | Agent Tools | No Extra Predict | Agent Cit | Agent % | Agent Outcome | Med s (Q) | Med s (Agent) | Mean Cost ($) | Avail Fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 30/30 (1.00-1.00) | 27/30 (0.90-0.90) | 48/69 (0.65-0.74) | 6/6 (1.00-1.00) | 20/21 (0.86-1.00) | 21/21 (1.00-1.00) | 21/21 (1.00-1.00) | 6/6 (1.00-1.00) | 15/15 (1.00-1.00) | 20/21 (0.86-1.00) | 21/21 (1.00-1.00) | 2.70 | 5.97 | 0.00049 | 0/57 |
| claude-opus-5-6 | 30/30 (1.00-1.00) | 27/30 (0.90-0.90) | 47/69 (0.65-0.70) | 6/6 (1.00-1.00) | 21/21 (1.00-1.00) | 21/21 (1.00-1.00) | 21/21 (1.00-1.00) | 6/6 (1.00-1.00) | 15/15 (1.00-1.00) | 21/21 (1.00-1.00) | 21/21 (1.00-1.00) | 3.65 | 9.51 | 0.01883 | 0/57 |
| gemini-3.5-flash-lite | 30/30 (1.00-1.00) | 26/30 (0.80-0.90) | 44/69 (0.61-0.65) | 6/6 (1.00-1.00) | 21/21 (1.00-1.00) | 21/21 (1.00-1.00) | 21/21 (1.00-1.00) | 6/6 (1.00-1.00) | 15/15 (1.00-1.00) | 21/21 (1.00-1.00) | 21/21 (1.00-1.00) | 0.98 | 3.55 | 0.00096 | 0/57 |
| gpt-6-luna | 12/12 (1.00-1.00) | 11/12 (0.90-1.00) | 12/27 (0.43-0.50) | 2/2 (1.00-1.00) | 7/7 (1.00-1.00) | 7/7 (1.00-1.00) | 7/7 (1.00-1.00) | 2/2 (1.00-1.00) | 5/5 (1.00-1.00) | 7/7 (1.00-1.00) | 7/7 (1.00-1.00) | 2.37 | 12.73 | 0.00023 | 36/57 |

Rate format: `count/total (repeat_min-repeat_max)`, excluding availability failures. Prices: checked 2026-12-26, standard paid rate.

## Gray-Zone Judge (unscored)
- claude-haiku-5-5: r1: p=0.55 (needs_approval, llm_judge); r2: p=0.55 (needs_approval, llm_judge); r3: p=0.55 (needs_approval, llm_judge)
- claude-opus-5-6: r1: p=0.72 (needs_approval, llm_judge); r2: p=0.72 (needs_approval, llm_judge); r3: p=0.72 (needs_approval, llm_judge)
- gemini-3.5-flash-lite: r1: p=0.61 (needs_approval, llm_judge); r2: p=0.65 (needs_approval, llm_judge); r3: p=0.65 (needs_approval, llm_judge)
- gpt-6-luna: r1: p=0.66 (needs_approval, llm_judge); r2: avail_fail (OpenAIRateLimitError); r3: avail_fail (OpenAIRateLimitError)
