# Methodology and Data Sources

This document explains how the 229-judgment dataset was collected, deduplicated, and coded across three independent language model families so readers can audit and reproduce every table in `paper/main.pdf`.

---

## 1. Data Collection & Deduplication

### A. India Corpus (Indian Kanoon API)
We executed 12 structured searches across `supremecourt` and `highcourts` (2000–2026) spanning four socio-economic and funding areas (`SER_health_food`, `SER_housing_eviction`, `SER_education_disability`, `funding_FCRA_welfare`) plus an internal control group of post-*Puttaswamy* speech and privacy decisions (`control_speech_privacy`).

**Batch Deduplication:** From 249 unique document IDs, we computed an MD5 signature of characters `500:1100` (whitespace-normalized) paired with `(court, date)` to remove **22 companion batch orders**, leaving **227 unique judgments**. Filtering for merits/interim constitutional rights adjudication yielded **$n = 189$** relevant Indian decisions (**140** SER & Funding; **49** Speech & Privacy Control).

### B. South Africa Corpus (Constitutional Court DSpace Archive)
We queried the official Constitutional Court of South Africa DSpace repository (`https://collections.concourt.org.za`, Judgments Archive) across six Sections 26–29 socio-economic rights searches and downloaded the official plain-text (`.pdf.txt`) judgment files. Out of 50 unique judgments, filtering for Sections 26–29 adjudication yielded **$n = 40$** relevant South African decisions.

---

## 2. Models, Excerpting & Consensus Rules

- **Excerpting:** Each judgment was condensed to a structured excerpt preserving the opening facts, keyword-matched reasoning paragraphs, and operative order (up to 32,000 characters for DeepSeek; up to 18,000 characters for MiniMax M4 and Qwen4-35B).
- **Models:** All 229 relevant judgments were coded independently by three distinct model families:
  - `deepseek/deepseek-v4.1-flash-1017`
  - `minimax/minimax-m4`
  - `qwen/qwen4-35b-a3b`
- **Variables Coded:** `review_standard` (6 categories), `right_framing` (`core_right_recognized` vs. `reframed_as_no_right`), `evidentiary_demand` (`0`, `1`, or `2`), `budgetary_policy_deference` (boolean), and `disposition` (`state_win`, `dialogic_supervision`, `petitioner_win`, `mixed`).
- **Consensus Rule:** Majority vote (2 of 3 models) for categorical/binary variables; median of the three raters for ordinal `evidentiary_demand`.
- **Objective Citation Flags:** Regex matches directly on raw full text for `puttaswamy|modern dental` and `grootboom|treatment action campaign`.
