# Sentiment Analysis of the 2026 Hungarian Election and Its Effects on Prediction Markets

**Group:** InterCity Cleaners — Fodor Kornél, Nagy Mihály, Szabó Bence, Szugyiczki Flóra
**Course:** Text Mining and Analysis (ADIN019NAMBB), Corvinus University of Budapest, 2026

## What this project does

We test whether textual signals from Hungarian political discourse moved the **Polymarket Fidesz–Tisza prediction-market spread** during the 2026 election campaign. The corpus has five sources: two government briefings (Kormányinfó, Lázárinfó), an opposition speech archive (Magyar Péter livestreams), and two news outlets with opposing editorial lines (independent Telex, pro-government Origo). The corpus runs from 18 June 2025 to election day, 12 April 2026.

The pipeline takes the 1,668-document cleaned corpus through document-level sentiment, aspect-based sentiment (per-aspect scores for Fidesz/Orbán and Tisza/Magyar Péter), BERTopic topic discovery, a populism + threat framing dictionary, time-series tests (stationarity, cross-correlation, Granger causality with block-bootstrap correction), a walk-forward predictive model, and a calibration check against the realized Tisza victory.

## How to reproduce

1. Install Python 3.11 and the dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate              # Windows
   # source .venv/bin/activate         # macOS / Linux
   pip install -r requirements.txt
   python -m huspacy download hu_core_news_md
   ```

2. Run every notebook end-to-end:
   ```
   make all
   ```
   On macOS / Linux this just works. On Windows without `make` installed, run the notebooks one by one in the order below (see `notebooks/` folder):

   1. `00_audit.ipynb` — corpus audit and validation
   2. `02_sentiment_doc_level.ipynb` — document-level sentiment
   3. `03_absa.ipynb` — aspect-based sentiment
   4. `06_bertopic.ipynb` — topic modelling
   5. `07_umap_narrative.ipynb` — UMAP narrative scatter
   6. `08_xcorr_granger.ipynb` — time-series and causality
   7. `10_predictive_walkforward.ipynb` — walk-forward prediction
   8. `11_calibration_and_postmortem.ipynb` — calibration against election outcome

   Total runtime is about 15–25 minutes on a modern laptop; the bootstrap step in notebook 08 is the slowest.

## What is in this folder

```
TEXTMINING_project_submission/
├── README.md            this file
├── requirements.txt     Python dependencies
├── Makefile             `make all` runs every notebook
├── paper/               the 10–12 page final paper (paper.pdf)
├── notebooks/           8 Jupyter notebooks (00 to 11)
├── src/                 Python modules called from the notebooks
├── data_clean/          cleaned corpus and intermediate outputs
├── data_raw/            raw Polymarket export (Bloomberg)
├── figures/             every figure that appears in the paper (PNG + SVG)
└── tables/              every table that appears in the paper (CSV; major ones also as MD)
```

## Data sources

- **Speeches:** Government briefings (Kormányinfó, Lázárinfó) and Magyar Péter's public livestreams, fetched from YouTube with `yt-dlp` and `youtube-transcript-api`. Source script: `src/build_speeches.py` and `src/build_mp_jandapr.py`.
- **News:** Telex articles via the public sitemap-driven REST API; Origo articles via XML sitemap discovery and `trafilatura` extraction. Source scripts: `src/build_telex.py`, M2 notebook (kept under `data_clean/` as `origo.csv`).
- **Polymarket prices:** Bloomberg-exported daily closes for the four prime-minister contract tickers (PLYMC5XK Orbán, PLYMC5XL Magyar, PLYMC5XM Dobrev, PLYMC5XN Toroczkai). Raw file: `data_raw/TM_Project_Polymarket_Data.xlsx`.

## LLM use

We used Claude Code (Anthropic) as a coding assistant during development — for boilerplate, debugging dependency conflicts, and reviewing drafts. All design decisions (research question, corpus, hypotheses, methods, interpretations) and all paper prose were authored by the team. The full LLM-use statement is in §6 of the paper.

## Sentiment models

The sentiment ensemble in notebooks 02 and 03 averages two multilingual XLM-RoBERTa models:

- **`cardiffnlp/twitter-xlm-roberta-base-sentiment`** — a multilingual 3-class (negative / neutral / positive) sentiment classifier trained by Cardiff NLP on tweets.
- **`NYTK/sentiment-hts5-xlm-roberta-hungarian`** — a Hungarian-specific 5-class sentiment classifier trained by the Hungarian Research Centre for Linguistics on the HTS5 corpus.

We project both models onto the canonical {negative, neutral, positive} label set and average the per-document probability distributions. The continuous score in [-1, +1] is the expectation under the averaged distribution.
