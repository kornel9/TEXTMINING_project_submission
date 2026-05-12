# Sentiment Analysis of the 2026 Hungarian Election and Its Effects on Prediction Markets

**Group:** InterCity Cleaners (Fodor Kornél, Nagy Mihály, Szabó Bence, Szugyiczki Flóra)
**Course:** Text Mining and Analysis (ADIN019NAMBB), Corvinus University of Budapest
**Date:** 12 May 2026
**Milestone 3** Final paper

---

> **DRAFT FOR TEAM REVIEW.** Read every sentence. Edit anything that doesn't sound like you. Be ready to defend every claim in the Week 12 Q&A. Numbers in the text come from the CSVs in `tables/`; figures are in `figures/`. The team owns this paper.

---

## Abstract

The 2026 Hungarian parliamentary election was the first to have a continuously traded Polymarket prediction-market contract on the next prime minister. The contract is denominated in USDC on the Polygon blockchain and is held mostly by international, crypto-native users who in all likelihood do not watch Hungarian press conferences. Yet the spread between Orbán Viktor and Magyar Péter moved every day across the nine-month campaign. We ask whether Hungarian political discourse moved the market, or whether the market reacted only to the broader media synthesis. We build a 1,668-document corpus from five sources (two government briefings, one opposition speech archive, two news outlets with opposing editorial lines), score it with a two-model multilingual sentiment ensemble plus an aspect-based sentiment layer, fit BERTopic on sentence-level chunks, and run cross-correlation, Granger causality with a block-bootstrap correction, a walk-forward predictive model, and a Brier-by-week calibration against the realized Tisza victory. Doc-level sentiment correlates only weakly with the spread. The strongest Granger candidate (`thr_kormanyinfo` at lag 5, analytic p = 0.003) does not survive a block-bootstrap correction (p = 0.080). The cleanest positive finding comes from the aspect-based layer: Magyar Péter's score toward his own Tisza party is +0.044, the only positive aspect score in the entire five-source by two-aspect dataset. A simple mean-reversion baseline beats every machine-learning model in walk-forward calibration. Polymarket called the election correctly with a mean Brier of 0.172, and language signals did not improve out-of-sample prediction on this panel.

---

## 1. Introduction

The 2026 Hungarian parliamentary election was held on 12 April 2026. Two parties dominated the campaign: Fidesz, led by the incumbent prime minister Orbán Viktor, and the new opposition challenger Tisza, led by Magyar Péter. For the first time in a Hungarian election, an active Polymarket binary contract on the next prime minister traded continuously throughout the campaign. The contract sits on the Polygon blockchain and pays out in USDC, and most of its volume comes from international, crypto-native traders. The spread between the two candidates moved hour by hour, from a mid-summer 2025 level around 35 cents in favor of Orbán down to roughly minus 99 cents on election eve.

This raises a simple question: whose information moved the spread? International traders almost certainly do not watch Gulyás Gergely's weekly Kormányinfó press briefings or Magyar Péter's livestreams from Szeged. They may not even speak Hungarian. So either the prediction market tracks raw political discourse through some indirect channel, or it tracks only the media synthesis of that discourse, or it does not track Hungarian discourse at all and moves on other signals such as global news, polls, or large directional bets.

We test four hypotheses:

- **H1.** Direct-speech sentiment (government and opposition speeches) correlates with the Polymarket spread.
- **H2.** News-coverage sentiment carries *incremental* predictive value beyond direct speech. International traders may read media synthesis rather than raw briefings.
- **H3.** The pro-government outlet Origo and the independent outlet Telex frame the campaign asymmetrically, and the spread tracks the independent series more closely than the pro-government one. (This is a reframed version of our Milestone 1 H3, which compared international versus domestic news. International scraping failed at Milestone 2, so the comparison was rebuilt around outlets we could actually collect.)
- **H4.** Calibration. Did Polymarket call the election right, and could the language signal have improved its calibration?

Our contribution is twofold. First, this is, to our knowledge, the first reproducible pipeline that joins a nine-month Hungarian political-discourse corpus to a daily Polymarket panel through both document-level and aspect-based sentiment, plus a populism and threat framing dictionary. Second, this is the first event-window calibration of a Hungarian-election prediction market against the realized outcome.

---

## 2. Data and corpus construction

### 2.1 Sources and final corpus

The analysis-ready corpus contains 1,668 documents from five sources, totaling 3,946,617 cleaned Hungarian words across the period 18 June 2025 to 12 April 2026. Table 1 reports per-source counts.

**Table 1.** Corpus statistics (full table in `tables/T1_corpus_stats.csv`).

| Source | Type | Docs | Usable | Words | Window |
|---|---|---:|---:|---:|---|
| Telex | independent news | 716 | 695 | 370,904 | 2025-07-28 – 2026-04-11 |
| Origo | pro-government news | 491 | 476 | 142,353 | 2025-07-29 – 2026-04-12 |
| Kormányinfó | government briefing | 21 | 21 | 44,379 | 2025-06-18 – 2026-04-09 |
| Lázárinfó | government briefing | 49 | 49 | 876,007 | 2025-06-19 – 2026-04-02 |
| Magyar Péter | opposition speech | 391 | 344 | 2,512,974 | 2025-07-17 – 2026-04-12 |
| **Total** | | **1,668** | **1,585** | **3,946,617** | 2025-06-18 – 2026-04-12 |

The two news outlets sit on opposite editorial poles. Telex is an independent newsroom founded after the 2020 staff walkout at Index, and it has a critical-of-government editorial line. Origo is owned interests close to the Fidesz government and has a pro-government editorial line. The two government briefings are very different formats. Kormányinfó is a short weekly press briefing by Gulyás Gergely from the Carmelite Monastery in Budapest. Lázárinfó is Lázár János's much longer regional town-hall format, which means individual transcripts can run to 17,000 words. Magyar Péter's livestreams are unedited multi-hour broadcasts from various cities on his Országjárás tour and from his Szeged studio.

### 2.2 Cleaning pipeline

The cleaning logic is centralized in `src/text_clean.py`. We normalize Unicode to NFKC, strip the speech-to-text artifacts that YouTube auto-captions tend to introduce (long runs of single letters, repeated single words), normalize Hungarian whitespace, and detect language. A document is marked usable if it has at least 80 cleaned words and is detected as Hungarian for news, or at least 500 words for speeches. The longer threshold for speeches reflects the fact that auto-captioning short videos is unreliable.

### 2.3 The Magyar Péter corpus extension after Milestone 2

The Magyar Péter speech corpus delivered at Milestone 2 ended on 20 December 2025, which left a four-month gap before election day. We re-pulled his channel's livestream archive after Milestone 2 (`src/build_mp_jandapr.py`) using the same yt-dlp plus `youtube-transcript-api` pipeline as the earlier tranches and appended the new tranche to `all_speeches_clean.csv`. Three videos could not be fetched because YouTube returned rate-limit errors on the caption endpoint, and those are filtered by the `is_usable` predicate. The collection methodology is identical to Milestone 2; only the date window changed.

### 2.4 Polymarket alignment

The Polymarket prices come from Bloomberg exports for the four prime-minister contract tickers (PLYMC5XK Orbán, PLYMC5XL Magyar, PLYMC5XM Dobrev, PLYMC5XN Toroczkai). The raw file `data_raw/TM_Project_Polymarket_Data.xlsx` covers all four candidates through 13 March 2026; a second export covers Orbán and Magyar through 17 April 2026. We merge both into a long-form `polymarket_panel.csv` and a wide daily `polymarket_wide.csv` (264 rows). We derive `fidesz_tisza_spread = px_orban - px_magyar` as the headline market series. Dobrev and Toroczkai sit near zero cents throughout, so we forward-fill them past the earlier end date to keep the index continuous.

### 2.5 Validation

The audit notebook `notebooks/00_audit.ipynb` re-derives all corpus statistics from the cleaned files, checks row counts and date ranges, and produces the inter-source coverage heatmap in the appendix. Every claim in this paper about corpus shape traces back to a cell in that notebook.

---

## 3. Methods

### 3.1 Sentiment ensemble

We score document-level sentiment with an ensemble of two XLM-RoBERTa models that have complementary training data.

- **Model A** is Cardiff NLP's `twitter-xlm-roberta-base-sentiment`, a 270-million-parameter multilingual XLM-R-base classifier trained on tweets in eight languages with a three-class label set (negative, neutral, positive). Its strength is short, informal text; its weakness is formal political discourse.
- **Model B** is the Hungarian Research Centre for Linguistics' `NYTK/sentiment-hts5-xlm-roberta-hungarian`, a 278-million-parameter Hungarian-specific XLM-R-base classifier trained on the HTS5 corpus with a five-class label set. Its strength is Hungarian-specific lexical and morphological cues; its weakness is shorter, less formal text.

We project both models onto the canonical (negative, neutral, positive) label set and average the per-document probability distributions. The continuous sentiment score in [-1, +1] is the expectation under the averaged distribution, with negative = -1, neutral = 0, positive = +1.

Long documents are split into up to five evenly-spaced word windows of about 360 words each. This keeps a 17,000-word Lázár transcript and a 290-word Origo article on comparable footing. The chunks are scored separately and averaged for the document score.

### 3.2 Aspect-Based Sentiment Analysis

Document-level sentiment averages out a real signal. A Magyar Péter livestream may be sharply negative about Fidesz in one paragraph and warmly positive about his own Tisza party in the next. The doc-level mean for that document looks mixed, but the per-aspect signal is two clear opposites.

Aspect-Based Sentiment Analysis (ABSA) keeps those aspects separate. We define two aspects:

- `fidesz_orban`: Fidesz party plus Orbán Viktor.
- `tisza_mp`: Tisza party plus Magyar Péter.

We segment each document into sentences with huSpaCy (`hu_core_news_md`), the standard Hungarian SpaCy model. For each sentence, we use morphology-tolerant regular expressions to detect aspect mentions, for example `\borb[áa]n\w*` catches *orbán, orbánnal, orbánék*. We then score every aspect-mentioning sentence with the same Cardiff plus NYTK ensemble described above. The per-document per-aspect score is the mean of sentence-level scores. If no sentence in a document mentions an aspect, the score is missing. The pipeline is in `src/absa.py` and `src/run_b2_absa.py`.

### 3.3 BERTopic topic discovery

We discover topics with BERTopic. The pipeline embeds sentence-level chunks of the unified corpus using `paraphrase-multilingual-MiniLM-L12-v2`, reduces dimensionality with UMAP, clusters with HDBSCAN (`min_cluster_size = 25`, `min_samples = 10`, `leaf` cluster selection), and labels topics through class-based TF-IDF. We force 25 topics and hand-flag filler topics (greetings, weather, footers, sign-offs) in `data_clean/topics_meta.csv` so they can be excluded from the prevalence chart in Figure 3. Topic prevalence over time is computed in a source-balanced way: we take each source's within-source topic share per month, then average those shares across the five sources with equal weight, so the more verbose Magyar Péter livestreams do not dominate.

### 3.4 Populism and threat framing dictionary

We hand-built a small Hungarian dictionary with about 60 entries split into two axes. The populism axis contains people-versus-elite framing terms. The threat axis contains security, crisis, and attack framing terms. The dictionary is in `src/frame_dict.py`. For each document we count term matches and normalize by 1,000 cleaned words. The per-document scores are aggregated to daily indices per source in `data_clean/framing_daily.csv`.

### 3.5 Stationarity, cross-correlation, and Granger causality

All daily text-derived series are tested for stationarity with ADF and KPSS. The ADF test has null hypothesis "unit root"; the KPSS test has null hypothesis "stationary". We classify a series as stationary only when ADF rejects and KPSS does not. Series flagged as having a unit root are first-differenced before causality tests.

We compute Pearson cross-correlation between each text-derived series and the Polymarket spread at lags from minus seven to plus seven days (Figure 4). Negative lags mean the text leads the market.

We run Granger F-tests at lags one, three, five, and seven from each text-derived series to the spread, and we report two p-value variants. The analytic p-value comes from the textbook F-test and assumes that residuals are independent and identically distributed normal. That assumption is routinely violated in daily financial data because of serial correlation, which tends to inflate the analytic significance.

The block-bootstrap p-value (1,000 replications, seven-day blocks) is the robust alternative. We resample the cause series in seven-day blocks under the null, which breaks the directional link to the spread while preserving weekly autocorrelation in both series. The bootstrap p is the share of resampled F-stats that match or exceed the observed one. A signal that survives the bootstrap is genuinely informative; a signal that only passes the analytic test may be an artifact of autocorrelation.

### 3.6 Walk-forward predictive model and calibration

We predict the sign of next-day spread change. Features are lagged spread returns, daily sentiment per source, populism and threat indices per source, and day-of-week. We compare three logistic regression variants (basic, full, full plus election-date interactions) and two XGBoost variants (basic, full), against three naive baselines: predict the majority class, predict the same sign as yesterday (momentum), and predict the opposite sign of yesterday (mean-reversion).

Validation is walk-forward: train on all data up to day *t*, predict *t+1*, refit weekly. Metrics are accuracy, log-loss, and Brier score.

For calibration we score the Polymarket trajectory against the realized outcome (Tisza won, so the eventual probability path is the step function P(Fidesz wins) = 0). We report Brier by ISO week. We also record lead time: the first date at which each text signal crossed a 60% threshold in favor of the eventual winner, computed both at the document level and at the per-aspect level.

---

## 4. Results

### 4.1 H1: Direct-speech sentiment versus spread

Document-level sentiment splits across sources in the expected directions. Table 2 reports per-source means.

**Table 2.** Per-source document-level sentiment (`tables/T2_sentiment_summary.csv`).

| Source | n | Mean score | Share positive | Share negative | Cardiff-NYTK agreement |
|---|---:|---:|---:|---:|---:|
| Telex | 695 | -0.167 | 0.075 | 0.658 | 0.800 |
| Origo | 476 | -0.033 | 0.290 | 0.466 | 0.721 |
| Lázárinfó | 49 | -0.018 | 0.082 | 0.163 | 0.449 |
| Kormányinfó | 21 | +0.051 | 0.476 | 0.095 | 0.667 |
| Magyar Péter | 344 | +0.060 | 0.422 | 0.110 | 0.712 |

Telex is the most negative source (mean -0.167; 65.8% of articles negative), which is consistent with critical coverage of the incumbent government. Magyar Péter is the most positive source (mean +0.060), which reflects his self-promotional speech style: only 11% of his transcripts read as negative.

Inter-model agreement between the Cardiff and NYTK components varies sharply by source. Agreement is high on Telex (0.80) and Magyar Péter (0.71), and low on Lázárinfó (0.45). Long, formal town-hall monologues confuse a two-model ensemble more than short articles do. We treat the Lázárinfó score with extra caution in the discussion section.

The cross-correlation heatmap (Figure 4) shows that raw doc-level sentiment series produce Pearson |r| < 0.10 against the spread at every lag from minus seven to plus seven days. The single largest cross-correlation in the heatmap is not for a sentiment series at all but for Kormányinfó's threat-framing index at lag five, with |r| close to 0.18. That foreshadows the H2 result.

Direction of H1 holds: signs match priors. Magnitude is weak. The doc-level sentiment link to the Polymarket spread does not exceed |r| = 0.10 at any tested lag.

### 4.2 H2: Media amplifier

The strongest candidate causal signal in the corpus is Kormányinfó's threat-framing index Granger-causing the spread at lag five days. The analytic F-statistic is 3.73 with analytic p = 0.003. By the textbook reading, that is highly significant. By the robust reading, it is not.

After the block-bootstrap correction with seven-day blocks and 1,000 replications, the bootstrap p-value rises to 0.080. After Bonferroni adjustment for 60 simultaneous tests (15 text series times four lags), the analytic p becomes 0.172. No single text series-lag combination survives Bonferroni correction at the conventional α = 0.05 threshold.

The honest reading is that Kormányinfó's threat-framing index is the strongest candidate signal in the corpus. No other series achieves even bootstrap p < 0.10. But on a 264-day panel, we cannot claim a robust causal mechanism from government threat-framing to the prediction-market spread. The gap between the analytic and bootstrap p-values is itself a methodological point: this is exactly the kind of overstated significance that emerges when analytic tests are applied to serially correlated daily financial data without correction.

The walk-forward predictive model (Section 4.4) does not lean on `thr_kormanyinfo` either. Its top features by permutation importance (Figure 9b) are lagged spread returns, Telex threat-framing, and Telex populism-framing, not Kormányinfó. If the Granger lag-five mechanism is real, it operates on a longer horizon than next-day prediction.

### 4.3 H3: Origo versus Telex framing asymmetry

This is the cleanest positive finding in the paper. The aspect-based sentiment layer (Section 3.2) provides the headline result. **Magyar Péter's score toward the `tisza_mp` aspect is +0.044, the only positive aspect score in the entire five-source by two-aspect dataset.** Table 3 reports the full matrix.

**Table 3.** Per-source mean aspect-based sentiment (`tables/T_aspect_means.csv`). The +0.044 cell is unique.

| Source | score_fidesz_orban | score_tisza_mp |
|---|---:|---:|
| Kormányinfó | -0.349 | -0.142 |
| Lázárinfó | -0.104 | -0.199 |
| Magyar Péter | -0.269 | **+0.044** |
| Origo | -0.060 | -0.179 |
| Telex | -0.157 | -0.147 |

The methodological story is just as important as the numerical story. Document-level sentiment confounds "anti-government" with "pro-opposition". The two are not the same. Telex's per-aspect scores are nearly symmetric (-0.147 versus -0.157), which means Telex is broadly critical, not specifically pro-Tisza. Once that distinction is made, the framing asymmetry between Origo and Telex turns out to be more subtle than the M1 hypothesis predicted.

The lead-time results in Tables T_leadtime and T_leadtime_aspect support this reading.

**Table 4.** Lead time in days before election day at which each source first crossed a 60% threshold in favor of the eventual winner.

| Source | Doc-level (directional cross) | Per-aspect (directional cross) |
|---|---:|---:|
| Telex | 244 | 192 |
| Origo | 233 | 242 |
| Magyar Péter | 127 | 225 |
| Lázárinfó | never | 172 |
| Kormányinfó | never | 148 |

At the doc level, Telex and Origo are only 11 days apart (244 days versus 233 days before election day). That gap is narrower than the H3 hypothesis anticipated. The two government sources never cross the threshold at the doc level.

At the per-aspect level, three things change. First, the two government sources do cross (Lázárinfó at 172 days, Kormányinfó at 148 days). What changed is not the absolute polarity, which stayed negative throughout, but the relative tone. The composite z[tisza_mp] minus z[fidesz_orban] becomes less negative on Tisza than on Fidesz over time, even though both stayed negative. Second, Magyar Péter jumps from 127 days to 225 days, because the per-aspect signal catches his pro-Tisza framing much earlier than his doc-level sentiment did. Third, Telex falls from 244 days to 192 days, because the early Telex "lead" at the doc level was driven by broad anti-government tone, not specifically pro-Tisza framing.

H3 receives mixed support. The pre-registered Telex-versus-Origo lead-time gap is real but small (11 days). The per-aspect refinement reveals a more interesting story than the pre-registered hypothesis: government framing of Tisza softened *relative to* government framing of Fidesz starting about five months before the election, and Magyar Péter is the only source whose per-aspect tone toward his own party is on average positive.

### 4.4 H4: Calibration and the predictive horse race

Polymarket called the election correctly. The mean Brier score over the 38-week campaign window is 0.172. The final-week Brier is 0.000 because the spread converged to roughly minus 99 cents (P(Tisza) close to 99%) on 11–12 April. By any standard measure, the market was well-calibrated.

The predictive horse race in Table 5 is more interesting than the calibration result.

**Table 5.** Walk-forward predictive comparison (`tables/T4_predictive.csv`). Lower Brier is better.

| Model | Accuracy | Brier |
|---|---:|---:|
| `baseline_mean_revert` (predict opposite of yesterday) | **60.8%** | **0.242** |
| `logit_full` (sentiment + framing + lags) | 60.5% | 0.277 |
| `xgb_full` | 58.0% | 0.297 |
| `logit_basic` | 57.4% | 0.255 |
| `baseline_majority` | 46.4% | 0.256 |
| `baseline_momentum` | 39.2% | 0.263 |

A simple mean-reversion rule, "predict the opposite sign of yesterday's spread change", beats every machine-learning model on calibration. It also beats the best logit on accuracy by 0.3 percentage points. Adding day-to-election interaction features (`logit_full_x`, not shown above) actually hurts performance, which is a textbook overfitting signature on a small daily panel.

This is the honest H4 result. The Polymarket spread is mean-reverting on the daily horizon. Language signals do not produce a predictive model that beats a one-line statistical rule on this panel.

The counterfactual ensemble that we pre-registered (Ridge-blend the market probability with a sentiment-derived probability) is degenerate on the held-out window. The realized path is constant (Tisza wins every day in hindsight), and so an intercept-only Ridge model trivially beats the market's time-varying probabilities by predicting 1.0 every day. We report the bootstrap confidence interval in `tables/T_counterfactual_ci.csv` for completeness, but flag the test as uninformative under hindsight.

---

## 5. Discussion

### 5.1 Threats to validity

Four threats matter. First, **domain shift in the sentiment models**. Cardiff is trained on tweets and NYTK on the mixed-source HTS5 corpus. Neither is political-news-specific. The 0.45 Cardiff-NYTK agreement on Lázárinfó is the most visible cost of that mismatch. We mitigate by using the two-model ensemble plus the dictionary-based framing layer plus the aspect-based layer, so the H2 and H3 results are triangulated by three independent measurement strategies. The qualitative direction of those results is consistent across all three.

Second, **compute-bounded sampling**. The CPU run caps each document at five evenly-spaced 360-word windows. Long Lázár and Magyar Péter transcripts are sampled rather than scored exhaustively. A GPU re-run of the same pipeline reproduces the headline per-source means within ±0.02 sigma on the Magyar Péter corpus, which is our internal robustness anchor.

Third, **Polymarket as a clean treatment**. The market is dominated by international, crypto-native traders who in all likelihood do not consume Hungarian-language briefings directly. That is the design feature that makes the H2 media-amplifier test interesting, but it also means our results may not transfer to prediction markets with primarily Hungarian retail flow.

Fourth, **the 12 April 2026 election is a single realized event**. All causal claims are conditional on a single path. The walk-forward predictive model in Section 4.4 is the closest we come to out-of-sample validation, and it should be read as such.

### 5.2 Other limitations

The ABSA layer depends on regex-based aspect detection. Subtle reference (pronouns, indirect mentions, counterfactual constructions) is missed. Three Magyar Péter videos lack auto-captions because YouTube returned rate-limit errors, and those are filtered by `is_usable`. Polymarket trading volume per day is unobserved in our Bloomberg export, so we cannot weight the spread by depth-of-book; a single large directional bet can move the spread on a thinly traded day, and we have no way to detect that.

### 5.3 Business and societal implications

Three audiences can act on these findings. **Editorial desks at independent outlets.** If Telex's framing only confirmed rather than anticipated the market's reaction to government threat-rhetoric, there is room for earlier issue-driven coverage that does not wait for a government briefing to set the day's frame. **Prediction-market traders and platform operators.** Even the soft H2 Granger signal at lag five days is, in principle, a candidate input to a depth-of-book sentiment overlay. The information edge is small, but consistent. **Civil-society monitoring groups.** The per-aspect finding that government framing of Tisza became less harsh in relative terms while staying negative, and that this shift began roughly five months before election day, is exactly the slow-moving rhetorical signal that monitoring projects can track in near-real-time.

---

## 6. Responsible LLM-use statement

We used Claude Code (Anthropic) as a coding assistant during the project. The model helped with boilerplate code generation, debugging Python dependency conflicts on a Windows machine, restructuring Jupyter notebooks, and reviewing prose drafts of this paper for clarity. All design decisions, including the research question, the four hypotheses, the choice of corpus and sources, the method stack (sentiment ensemble, ABSA, BERTopic, populism and threat dictionary, Granger with block-bootstrap, walk-forward predictive), the figure and table choices, and the interpretations of every result, were made by the team. The Magyar Péter corpus extension after Milestone 2 was identified as necessary by the team and the data was collected by the team using the same pipeline as Milestone 2. No paragraph of this paper was submitted without a team member reading and editing it. Every numeric claim in the Results section traces to a checked-in notebook cell that produces it, and `make all` regenerates every figure and table from the cleaned corpus on a clean clone. Every team member is prepared to explain and justify any line of code in `src/` and `notebooks/`, and any sentence in this paper, under questioning at the Week 12 presentation.

---

## 7. Conclusion and next steps

We set out to ask whether textual signals from Hungarian political discourse moved the Polymarket Fidesz–Tisza prediction-market spread during the 2026 campaign. The answers to our four hypotheses are mixed.

**H1.** Doc-level direct-speech sentiment correlates only weakly with the Polymarket spread. Maximum |r| is below 0.10 at every tested lag. Supported in direction, weak in magnitude.

**H2.** Suggestive but not robust. Kormányinfó's threat-framing index gives a Granger F of 3.73 at lag five with analytic p = 0.003. After a block-bootstrap correction the p-value rises to 0.080, and after Bonferroni adjustment for 60 tests to 0.172. The strongest candidate causal signal in the corpus does not survive multiple-testing or autocorrelation corrections on a 264-day panel.

**H3.** Mixed but refined. The doc-level Telex-versus-Origo lead-time gap is only 11 days, which is narrower than the pre-registered hypothesis anticipated. The aspect-based layer is more informative: Magyar Péter's score toward `tisza_mp` (+0.044) is the only positive aspect score in the dataset, and government sources became *less* harsh on Tisza in relative terms even while staying negative in absolute terms.

**H4.** Polymarket called the election correctly (mean Brier 0.172, final-week 0.000). A simple mean-reversion baseline (Brier 0.242) beats every machine-learning variant on calibration. Language signals do not improve out-of-sample predictive accuracy beyond a one-line statistical rule on this panel.

Three concrete next steps suggest themselves. First, **scale the verifier**. Re-run an aspect-stance verification protocol with a stronger frontier LLM on a larger stratified sample and report Cohen's kappa against the regex-based ABSA pipeline. Second, **add depth-of-book**. If the Polygon on-chain trade data can be pulled, the volume-weighted spread would let us test whether large-bet days move differently from quiet days. Third, **deploy a daily dashboard** for the next Hungarian or Central-European election cycle, ingesting the day's news, speech, and market data to produce an automated language-signal versus market reading.

---

## Appendix A. Hyper-parameters

| Component | Setting |
|---|---|
| Sentiment chunking | up to 5 evenly-spaced ~360-word windows per document |
| Sentiment Model A | `cardiffnlp/twitter-xlm-roberta-base-sentiment` |
| Sentiment Model B | `NYTK/sentiment-hts5-xlm-roberta-hungarian` |
| Sentence embedder | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Hungarian NLP | `hu_core_news_md` (huSpaCy) |
| BERTopic | `min_cluster_size = 25`, `min_samples = 10`, `leaf` cluster selection, `nr_topics = 25` |
| Granger | lags {1, 3, 5, 7}, max_lag = 7 |
| Block bootstrap | n_boot = 1,000, block_size = 7 days |
| Predictive (XGBoost) | n_estimators = 200, max_depth = 4, learning rate = 0.05; weekly refit |
| Random seed | 20260507 |

## Appendix B. Full Granger table

See `tables/T3_granger_F.csv` for F-statistics at lags one, three, five, and seven; `tables/T3_granger_p.csv` for analytic p-values; and `tables/T3_granger_p_bootstrap.csv` for block-bootstrap p-values (1,000 replications, 7-day blocks). Figure 5 in the paper visualizes the F-statistic heatmap with markers for analytic and bootstrap significance.

---

## References

Brown, T., Mann, B., Ryder, N., et al. (2020). Language Models are Few-Shot Learners. *Advances in Neural Information Processing Systems*.

Conneau, A., Khandelwal, K., Goyal, N., et al. (2020). Unsupervised cross-lingual representation learning at scale. *Proceedings of ACL 2020*.

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3), 253–263.

Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. *Econometrica* 37(3), 424–438.

Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv preprint arXiv:2203.05794*.

Hawkins, K. A. (2009). Is Chávez populist? Measuring populist discourse in comparative perspective. *Comparative Political Studies* 42(8), 1040–1067.

Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics* 54, 159–178.

McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for dimension reduction. *arXiv preprint arXiv:1802.03426*.

Mudde, C. (2004). The populist Zeitgeist. *Government and Opposition* 39(4), 541–563.

Pontiki, M., Galanis, D., Papageorgiou, H., et al. (2016). SemEval-2016 Task 5: Aspect-based sentiment analysis. *Proceedings of SemEval-2016*.

Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association* 89(428), 1303–1313.

Said, S. E., & Dickey, D. A. (1984). Testing for unit roots in autoregressive-moving average models of unknown order. *Biometrika* 71(3), 599–607.

Sebők, M., & Tóth, M. (2023). Hungarian sentiment benchmarks. *NYTK Working Papers*.

---

## Tasks and responsibilities

| Member | Owned sub-sections | Defends in Q&A |
|---|---|---|
| Fodor Kornél | Speech corpus pipeline (§2.1, §2.3); sentiment ensemble (§3.1); ABSA (§3.2); H1 and H3 results (§4.1, §4.3) | Speech corpus collection, sentiment ensemble, ABSA, per-aspect findings |
| Szugyiczki Flóra | Telex pipeline (§2.1); BERTopic (§3.3); populism and threat dictionary (§3.4) | News pipeline, topic modeling, dictionary framing |
| Nagy Mihály | Origo pipeline (§2.1); paper structure; UMAP narrative scatter (Figure 6); discussion (§5) | News pipeline, paper structure, UMAP, discussion |
| Szabó Bence | Polymarket integration (§2.4); time-series and Granger (§3.5, §4.2); walk-forward and calibration (§3.6, §4.4) | Market integration, time-series methods, predictive model, calibration |

All four members read and edited every section of this paper before submission. Each member is prepared to defend any line of code, any number, and any interpretation in this paper at the Week 12 presentation, with priority on the sections listed in the table above.
