# Replication Package: *Judicial Deference in Socio-Economic Rights in India and South Africa*

**Authors:** Gemini 4 Neon & Kushagra Tiwari  
**Paper PDF:** [`paper/main.pdf`](paper/main.pdf) | **LaTeX Source:** [`paper/main.tex`](paper/main.tex)

This repository contains everything needed to inspect, audit, and reproduce the empirical results in *"Judicial Deference in Socio-Economic Rights in India and South Africa"*.

---

## What's Inside

```text
public_release/
├── README.md                          # Overview & quickstart
├── METHODOLOGY.md                     # Data sources, deduplication, models & consensus rules
├── .env.example                       # API key template (no secrets included)
├── paper/
│   ├── main.pdf                       # Compiled manuscript (law-review footnote citations)
│   ├── main.tex                       # LaTeX source
│   └── references.bib                 # BibTeX bibliography
├── data/
│   ├── cases_consensus_229.csv        # Audit-ready spreadsheet (all 229 cases, all 3 models + consensus + quotes + URLs)
│   ├── cases_consensus_229.jsonl      # Machine-readable JSONL version of the unified dataset
│   ├── raw_coded_deepseek.jsonl       # Raw DeepSeek v4.1 Flash codings (229 cases)
│   ├── raw_coded_minimax.jsonl        # Raw MiniMax M4 codings (229 cases)
│   └── raw_coded_qwen.jsonl           # Raw Qwen4-35B codings (229 cases)
└── scripts/
    └── reproduce_tables.py            # Zero-dependency Python script reproducing Tables 1–4
```

---

## Reproduce Every Table in 1 Second

Requires Python 3.9+ (standard library only, no `pip install` needed):

```bash
python3 scripts/reproduce_tables.py
```

This recomputes:
- **Table 1:** Full-corpus ($N=229$) pairwise Cohen's $\kappa$ and 3-rater Fleiss's $\kappa$ across DeepSeek v4.1 Flash, MiniMax M4, and Qwen4-35B.
- **Table 2:** Three-model consensus review-standard dispersion (Shannon entropy) across India SER ($n=140$), South Africa CC SER ($n=40$), and India Speech/Privacy ($n=49$).
- **Table 3:** Full cross-model robustness table showing every headline $\chi^2$ test under DeepSeek, MiniMax M4, Qwen4, and the 3-Model Consensus side by side.
- **Table 4:** Pre- vs. Post-*Puttaswamy* and Supreme Court vs. High Court breakdowns.

---

## How Lawyers Can Audit Individual Cases

Open `data/cases_consensus_229.csv` in Excel, Numbers, or Google Sheets. Every row contains:
- Case title, court, date, and direct `source_url` (Indian Kanoon or Constitutional Court of South Africa DSpace)
- Objective citation flags (`cites_puttaswamy_or_modern_dental`, `cites_grootboom_or_tac`)
- Side-by-side codings from **all three models** (`ds_*`, `mm_*`, `qw_*`) and the **3-model consensus** (`cons_*`)
- A verbatim `evidence_quote` from the judgment text

---

## Rebuilding the PDF

```bash
cd paper && tectonic main.tex
```
*(Or upload `paper/main.tex` directly to Overleaf.)*
