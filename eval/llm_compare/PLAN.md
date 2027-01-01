# LLM comparison: plan written before the runs (2026-12-26)

## Question
Which hosted language model should RiskGate use by default, and does a large model do this job better than small ones?

## Models
| Model | Role | Price per 1M tokens, input / output (USD, checked 2026-12-26) |
|---|---|---|
| gemini-3.5-flash-lite | small, current default | 0.30 / 2.50 (free tier used here) |
| claude-haiku-5-5 | small | 0.10 / 0.50 |
| gpt-6-luna | small | 0.10 / 0.50 |
| claude-opus-5-6 | large reference, not a candidate for the default | 4.00 / 20.00 |

Every model runs with the provider's default settings, because current models reject or ignore a custom temperature.

## Material, the same for every model
- 10 answerable document questions, with the same retrieved passages (120-word chunks, top 4).
- 2 unanswerable questions. In the app these are refused by the retrieval score before any LLM call, so here the score gate is bypassed on purpose to test the model itself.
- 7 agent requests: low, gray and high risk commits, a document question, an off-topic question, a broken link, and two links in one request.
- 3 repeats.

## Measures
1. Questions: valid citations, gold section cited, expected phrases (weak: a correct paraphrase can miss them), refusal of the unanswerable questions.
2. Agent: every check fixed in `eval/llm_compare.py` (tools chosen by the model itself, no unneeded prediction, verified citation, percentages that match the prediction, expected outcome).
3. Seconds spent in LLM calls, tokens and cost.
4. Blind human grade (correct / partly / wrong) of the answers of repeat 1, with model names hidden.

## Rules
- A call that fails because of a rate limit, a timeout or a server error is an availability failure. It is counted separately and is not a wrong answer.
- With 10 questions, a difference of 1 or 2 questions counts as a tie. Between tied small models, the default is chosen by cost, speed and whether other people can run it with a free key.
- The gray-zone judge has no correct label here. Its probabilities are reported, not scored.
- The risk zone comes from the trained classifier in code, so no language model can change it.

## Known limits
- The answers of gemini-3.5-flash-lite to the 12 questions were seen once (one run on 2026-12-26) before this plan was written.
- The questions and the agent requests were written by the project itself, and there are few of them.
- One free-tier model and three paid ones: speed and failures also reflect the plan, not only the model.

## Change after the start (2026-12-26)
gpt-6-luna finished repeat 1 (all 19 items) and 2 items of repeat 2. Then the OpenAI account reached its free limit (50 requests per day), and the remaining 36 items failed with a rate-limit error. The subscriber credits can be claimed only 7 days after the subscription starts, which is too late for this project. Decision, made before any score was calculated: gpt-6-luna is compared with repeat 1 only, and its missing repeats are reported as an account limit, not as a property of the model. The other three models keep 3 repeats.

## Grading rule for the blind grade (final version, written before any grade)
- correct: answers the question and contains the main key points.
- partly: a main key point is missing, or a smaller part of the answer conflicts with the key points.
- wrong: the main point conflicts with the key points, or the question is not answered.
Extra detail that does not conflict with the key points, length and formatting do not count. One person (the author) grades. An earlier version of this rule counted content outside the reference as "partly"; it was changed when the long reference text was replaced by short key points.

## Round 2: harder questions (written 2026-12-26, before any run or search with them)
Reason: in round 1 every model was close to full marks, so the automatic scores could not separate them.
- 8 questions in eval/rag_questions_hard.json (SHA-256 9373fb4b281573894e3c49af394674122cfceea06bfe6dc1e9dcd60b477b987b): two that need two documents, two with a false premise, two on topics the documents do not cover, two that use other words than the documents.
- The questions and key points were written from the documents only. No retrieval score or model answer was seen for them.
- Path: the normal app path (search, score gate, then the model). So a wrong answer can come from the search or from the model, and the report separates the two: it shows for each question whether the right section was among the four passages.
- Models: gemini-3.5-flash-lite, claude-haiku-5-5, claude-opus-5-6, 3 repeats. gpt-6-luna is left out because its free limit is used up.
- Automatic checks are weak here (a false premise needs a reader), so the blind human grade is the main measure. Reference in the sheet: the key points.
- 8 questions are few: a difference of 1 question is a tie.

## Change to the blind sheet of round 1 (2026-12-26, before any grade was given)
The reference text in the first version of the sheet was the start of the source section, cut at 900 characters. For question q01 the sentence with the answer was cut off, so nobody could grade with it. The reference is now a list of key points taken from the documents (field key_points in eval/rag_questions.json). The questions, the model answers and the automatic scores did not change. The key points were written after the author's assistant had seen some of the answers, but from the document text only.
Known weakness of the automatic score: for q10 only one section counts as the right one, although another section (2.4, last paragraph) also answers it.
