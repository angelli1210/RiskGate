# Project context for NotebookLM (upload this file together with the 5 PDFs)

## Files to upload as sources
1. `01_ApacheJIT_MSR2022.pdf` - ApacheJIT dataset (Keshavarz & Nagappan, MSR 2022)
2. `02_LApredict_ISSTA2021.pdf` - Deep just-in-time defect prediction: how far are we? (Zeng et al., ISSTA 2021)
3. `03_McIntosh_Kamei_TSE2018.pdf` - Are fix-inducing changes a moving target? (McIntosh & Kamei, IEEE TSE 2018)
4. `04_Shahini_Calibration_2025.pdf` - On the calibration of just-in-time defect prediction (arXiv 2504.12051, 2025)
5. `05_Agentic_Code_Review_Vision_2026.pdf` - Rethinking code review in the age of AI: a vision for agentic code review (arXiv 2605.17548, 2026)
6. This file

## What I am building
RiskGate, a commit-risk review assistant.
- A reviewer pastes a GitHub commit link into a web page (Streamlit).
- The backend (FastAPI) fetches the commit from the GitHub API and computes single-commit change metrics: la, ld, nf, nd, ns, ent. The `fix` column is NOT used: EDA showed it is an artifact of how the dataset was built (no fix=True before 2010; clean commits linked to bug fixes were removed), so it leaks the label. The `project` column is not used either (hadoop subproject names reveal the label).
- A classifier trained on ApacheJIT predicts the probability that the commit is bug-inducing.
- A LangGraph agent picks tools by request type: a document question uses retrieval only; a commit evaluation calls /predict, turns the top risk factors into a search query, and retrieves code review guidelines (Google eng-practices, OWASP Code Review Guide) with RAG.
- A 3-zone gate: high-risk commits always go to human approval (web buttons first, Telegram as a thin extra channel); low-risk commits are saved automatically; in the gray zone a hosted judge model (Jev) can add human review within a +5% budget, never remove it. Approval creates a GitHub issue on a dummy repo.

## Evaluation plan
- The whole apachejit_total.csv is split by year: train 2003-2014, validation 2015-2016, test 2017-2019 (fixed now, evaluated once). The provided 50:50 undersampled train file is not used. Buggy rates of the test years are not looked at during EDA.
- Class imbalance is handled with class_weight; probabilities are calibrated on validation (isotonic vs Platt to be decided).
- Gate thresholds are fixed as score values on validation: the upper one from reviewer capacity (e.g. top 10% of commits), the lower one from a recall target (e.g. 80% of buggy commits above it).
- Metrics: AUC, PR-AUC, F1, MCC, Brier score, Recall@20%Effort, Popt. Test results are also reported per year (2017, 2018, 2019) because of label delay.
- Experiment E1: random vs time-ordered split, and class_weight / undersampling before and after calibration, and how each changes the share of commits sent for approval.
- Experiment E3: inside the gray zone, does Jev's probability ranking (which adds the commit message) find bug-inducing commits better than the risk-score ranking? Main metric: AUC inside the gray zone with paired bootstrap CIs; baselines: risk score, random, risk model + project information.

## Questions I want to answer while reading
- ApacheJIT: what does each of the 14 features mean, and how were bug-inducing labels created?
- LApredict: why does "lines added + logistic regression" match DeepJIT and CC2Vec? How was the data split?
- McIntosh & Kamei: how much and why does JIT model performance drop over time? How were periods built?
- Shahini: how miscalibrated are JIT defect probabilities, and which calibration methods helped?
- Agentic code review vision: where do JIT risk, RAG and the human quality gate appear, and what is not evaluated?

## Suggested questions to ask NotebookLM
- Compare how papers 2, 3 and 4 split training and test data. Cite the section for each.
- Which ApacheJIT features can be computed from a single commit, and which need repository history?
- What limitations of SZZ-based labels do these papers mention?
- What does paper 5 propose that my project implements, and what does my project add or leave out?
- List every evaluation metric used across the five papers and what each one measures.

Always ask NotebookLM to cite the page or section, and check the citation in the PDF before writing it in the report.
