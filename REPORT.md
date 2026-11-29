# SMS Spam Detection — SMS Spam Collection Dataset

## Complete Report — Repo 04 of the GitHub 200-Notebooks Project

**Notebook:** `sms-spam-detection.ipynb` (46 cells: 0 markdown, 46 code, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**Notebook format note (new user rule, 29 November 2026):** this notebook
contains **no markdown cells at all** — code cells only, with short `# EDA n`
comments marking the 30 EDA cells. All explanation, graphs and tables live in
this report and in `README.md`, not in the notebook.

**What changed in this rebuild:** training and results are identical to the
checked baseline — same split (seed 42), same four cleaning steps, same
TF-IDF + Random Forest pipeline, and the same verified numbers. Only the
variable names were renamed consistently throughout the notebook, and a 30-cell
EDA (EDA 1–30) plus validation (5-fold CV, ROC curves, learning curve, top
features) were added. No new models were added and nothing in the training
pipeline was changed.

**Correction to the task brief:** the brief described the source models as
"TF-IDF + Logistic Regression / Naive Bayes". The downloaded source file
actually uses **TF-IDF + Random Forest only** (four steps, `n_estimators=100`,
seed 42). This reproduction follows the real source file, not the brief's
description.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/daule7/daulet-aidarkhan-nlp-lab-3 |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/04-sms-spam/daulet-aidarkhan-nlp-lab-3.ipynb` (10 KB, as downloaded) |
| Author | daule7 (Kaggle username) |
| Published | 2026-10-08 |
| License | Apache 2.0 (stated on the Kaggle page) |
| Dataset used by the source | SMS Spam Collection Dataset (UCI ML Repository, dataset 228) |
| Models in the source | TF-IDF + Random Forest, in 4 cleaning steps (see Section 4) |
| Note on the source page | "Copied from SelcukCan (+208, −6)"; runtime 40 s; 12 views at crawl time |

**Attribution:** This repo is a reproduction and extension of the Kaggle notebook above.
The original work is by daule7, licensed under Apache 2.0. The new notebook,
the 30-cell EDA, the validation tables and this report are new work built on it.
The source notebook is kept unchanged in `_source-archive/04-sms-spam/` for audit
only; it is not part of this repo folder.

**Important note on the source file:** The downloaded source `.ipynb` contains
**13 cells (5 markdown, 8 code) and 0 stored outputs** (all execution counts
are empty). That means **no accuracy or other result can be read from the file
itself** — there is no claimed number written in the file to copy. The
"claimed best 97.67%" in Section 5 comes from the project brief for this repo.
Section 5 therefore marks the claim's origin honestly and compares it with the
numbers produced by re-running the code — and the re-run reproduces 97.67%
exactly (Steps 1 and 3). Nothing in this report is copied from a claim that
does not exist in the file.

What the source code does (by cell number in the downloaded file):

- **Cells 0–1:** markdown — task description and dataset links (UCI dataset 228
  and the Kaggle dataset page).
- **Cell 2:** imports; loads the data from
  `https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv`;
  maps ham → 0, spam → 1; train/test split (80/20, seed 42, stratified).
- **Cells 3–4:** STEP 1 — strip non-letters, TF-IDF (`lowercase=False`),
  Random Forest (`n_estimators=100`, seed 42).
- **Cells 5–6:** STEP 2 — strip non-letters + lowercase, TF-IDF, Random Forest.
- **Cells 7–8:** STEP 3 — strip non-letters + lowercase + remove stopwords
  (sklearn `ENGLISH_STOP_WORDS`), TF-IDF, Random Forest.
- **Cells 9–10:** STEP 4 — strip non-letters + lowercase + stopwords + Porter
  stemming (`nltk.stem.PorterStemmer`), TF-IDF, Random Forest.
- **Cells 11–12:** STEP 5 — accuracy comparison bar chart, confusion matrices
  for all four steps, best model.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | SMS Spam Collection Dataset (UCI ML Repository, dataset 228) |
| Source used for this reproduction | The source notebook's own load URL: https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv (same file the source loads in its cell 2) |
| Local copy in this repo | `data/sms.tsv` (5,572 rows, 503 KB, saved from that URL) |
| Kaggle dataset attempt | `kaggle datasets download -d uciml/sms-spam-collection-dataset` **succeeded** — `data/spam.csv` (5,572 rows) is kept in this repo as the Kaggle copy. Kaggle reports its license as **unknown**. |
| Why the notebook loads the .tsv, not the Kaggle .csv | The Kaggle CSV is the same dataset but in a different row order (1,166 label positions differ from the source file) and its messages are split across `Unnamed: 2–4` columns wherever a message contains a comma. Loading the Kaggle CSV would give a different train/test split than the source. The .tsv is the exact file the source loads, so it reproduces the source split exactly. |
| Rows | **5,572** |
| Columns | **2** — `label` (ham/spam), `message` (text); `target` (0/1) is derived |
| Target | `target`: 0 = ham, 1 = spam |
| Target distribution | ham: **4,825 (86.59%)**; spam: **747 (13.41%)**. The data is imbalanced — spam is the minority. |
| Duplicated rows | **403** duplicate messages (309 ham, 94 spam); kept as-is — repeated texts are a real property of this data |
| Literal missing values (NaN) | **0** in both columns; **0** empty messages |
| Train / test split | 80/20, stratified, seed 42 → train **4,457** (3,859 ham, 598 spam), test **1,115** (966 ham, 149 spam) — exactly the split in the task brief (4457 / 1115) |

### Text lengths

Full table: `outputs/tables/dataset_summary.csv`.

| Measure | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| Characters per message | 80.49 | 59.94 | 2 | 36 | 62 | 122 | 910 |
| Words per message | 15.60 | 11.40 | 1 | 7 | 12 | 23 | 171 |
| Mean word length | 4.27 | 1.14 | 1.50 | 3.67 | 4.11 | 4.68 | 49.00 |

By label (full table: `outputs/tables/eda30_length_summary.csv`):

| Label | Mean chars | Median chars | Mean words | Median words | Mean word length |
|---|---|---|---|---|---|
| ham | 71.48 | 52 | 14.31 | 11 | 4.17 |
| spam | 138.67 | 149 | 23.91 | 25 | 4.97 |

Spam messages are about twice as long as ham messages, and use slightly
longer words.

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each marked with a short
`# EDA n` comment (no markdown cells anywhere in the notebook). Every cell
produces a real output (table or chart). All EDA cells work on a copy of the
data (`eda_df`), so they cannot change the training data or the results.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 5,572 rows; `label`/`message` text, derived `target`, length columns |
| 2 | First 10 rows | `head(10)` | Real SMS text; spam visible from row 2 ("Free entry…") |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Target balance | Counts, % and bar chart | ham 4,825 (86.59%) vs spam 747 (13.41%) — imbalanced |
| 5 | Descriptive statistics | `describe()` of length columns | Mean 80.5 chars / 15.6 words; max 910 chars / 171 words |
| 6 | Length by label | Group stats + histograms | Spam mean 138.7 chars vs ham 71.5; spam is tightly clustered (133–157 chars at 25–75%) |
| 7 | Word count by label | Group stats | Spam mean 23.9 words vs ham 14.3; spam max 35 words vs ham 171 |
| 8 | Character-length histogram | Overall distribution | Right-skewed; median 62 chars |
| 9 | Word-count histogram | Overall distribution | Right-skewed; median 12 words |
| 10 | Missing values and duplicates | NaNs, empty, duplicates | 0 NaNs, 0 empty; 403 duplicate messages (309 ham, 94 spam) |
| 11 | Duplicate messages by label | Rows in duplicated texts, most repeated | "Sorry, I'll call later" ×30; 503 ham + 181 spam rows sit in duplicated texts |
| 12 | Most common words — ham | Top 20 + bar chart | "i" 2,962, "you" 1,948, "to" 1,562 — ordinary chat words |
| 13 | Most common words — spam | Top 20 + bar chart | "to" 691, "call" 370, "free" 228, "txt" 170, "mobile" 129 |
| 14 | Most common words — overall | Top 20 + bar chart | "i" 3,032, "to" 2,253, "you" 2,247 |
| 15 | Most common bigrams — ham | Top 15 + bar chart | "i m" 405, "lt gt" 276 (HTML artefacts), "i ll" 204 |
| 16 | Most common bigrams — spam | Top 15 + bar chart | "you have" 73, "call now" 59, "have won" 54, "to claim" 47 |
| 17 | Longest messages | Top 10 by characters | All 10 are ham (910 chars max) — long personal/chain messages; longest spam is 223 chars |
| 18 | Shortest messages | Top 10 by characters | One-word ham replies ("Ok", "Yup", ":)") |
| 19 | Spam-marker patterns | 10 patterns, counts by label | Long digit runs: 78.31% of spam vs 0.06% of ham; "claim"/"prize": 0 ham messages |
| 20 | Messages containing digits | % by label | 94.78% of spam vs 15.65% of ham contain a digit |
| 21 | Character-length bins vs spam rate | Bands + rate table and chart | ≤40 chars: ~0.4–1.2% spam; 100–150: 32.1%; 150–200: 52.9%; >200: 0.9% (long ham chains) |
| 22 | Word-count bins vs spam rate | Bands + rate table and chart | ≤10 words: ~1% spam; 20–30 words: 43.9%; >50 words: 0% spam |
| 23 | Vocabulary size | Unique words overall and per label | 7,785 overall; ham 6,757; spam 2,101; 1,028 words appear only in spam |
| 24 | Average word length by label | Group stats + bar chart | Spam 4.97 vs ham 4.17 mean word length |
| 25 | Exclamation marks and all-caps | % by label | "!" in 49.0% of spam vs 11.65% of ham; all-caps words per message 2.39 vs 0.42 |
| 26 | Most spam-indicative words | Spam rate per word (count ≥ 20) | "prize" 1.000, "claim" 1.000, "uk" 0.986, "www" 0.980, "txt" 0.923, "free" 0.747 |
| 27 | Character-length boxplot by label | Boxplot | Spam box sits clearly higher; ham has a very long upper tail |
| 28 | Word-count boxplot by label | Boxplot | Spam box (22–28 words) sits above ham (7–19 words) |
| 29 | Characters vs words scatter | Scatter, coloured by label | Spam forms a tight band around 130–160 chars / 22–30 words |
| 30 | Length summary by label | Mean/median table | Spam: 138.67 chars, 23.91 words; ham: 71.48 chars, 14.31 words |

**Main EDA conclusions:** spam is longer, more digit-heavy and more formulaic
than ham. A handful of words ("prize", "claim", "free", "txt", "win") and
patterns (long digit runs, £, URLs) appear almost only in spam. Length alone
is a strong signal in the 100–200 character band (32–53% spam) but not at the
extremes — the very longest messages (>200 chars) are almost all ham chain
messages. The vocabulary is small (7,785 unique words) and 1,028 words occur
only in spam.

---

## 4. Models

All four models are TF-IDF + Random Forest (`n_estimators=100`,
`random_state=42`, `n_jobs=-1`), exactly as in the source. They differ only in
the text cleaning step before TF-IDF.

| Step | Cleaning | TF-IDF | Vocabulary |
|---|---|---|---|
| Step 1 | Strip non-letters only | `lowercase=False` | 8,698 |
| Step 2 | Strip non-letters + lowercase | default | 6,829 |
| Step 3 | Strip non-letters + lowercase + remove stopwords (sklearn `ENGLISH_STOP_WORDS`) | default | 6,564 |
| Step 4 | Step 3 + Porter stemming (`nltk.stem.PorterStemmer`) | default | 5,459 |

No NLTK data download was needed: `PorterStemmer` needs no corpus data, and
stopwords come from sklearn's built-in `ENGLISH_STOP_WORDS`. No tuning was
added — the source has no tuning step, and the task forbids new models that
change the main results.

---

## 5. Results — claimed vs reproduced accuracy

The source file has no stored outputs, so the claim below is the one given in
the project brief for this repo ("claimed best 97.67%"), not a number read from
the file. The "Reproduced" column is what this project actually measured by
running the code (test set n=1,115, seed 42).

| Model | Claimed accuracy (brief) | Reproduced accuracy (this run) | Reproduced precision (spam) | Reproduced recall (spam) | Reproduced F1 (spam) | Reproduced ROC-AUC |
|---|---|---|---|---|---|---|
| Step 1 (clean only) | 97.67% (best) | **0.9767** | 1.0000 | 0.8255 | 0.9044 | 0.9848 |
| Step 2 (+ lowercase) | — | 0.9695 | 1.0000 | 0.7718 | 0.8712 | 0.9886 |
| Step 3 (+ stopwords) | — | **0.9767** | 1.0000 | 0.8255 | 0.9044 | 0.9867 |
| Step 4 (+ stemming) | — | 0.9758 | 1.0000 | 0.8188 | 0.9004 | 0.9806 |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** the claimed best accuracy of **97.67% is verified** —
Steps 1 and 3 both reproduce it exactly (1,089 of 1,115 test messages
correct). Lowercasing alone (Step 2) is the worst step (96.95%): merging
"FREE"/"Free"/"free" and "Call"/"call" destroys a useful case signal, and
Step 1's case-sensitive vocabulary keeps it. Stopword removal (Step 3) recovers
the full 97.67% with a smaller vocabulary. Stemming (Step 4) is a touch worse
(97.58%). Every step has spam precision 1.0000 (no ham message is ever flagged
as spam) and spam recall 0.77–0.83 — the models miss 26–34 of the 149 spam
messages in the test set.

**Best test accuracy (tied, 0.9767):** Step 1 and Step 3.
**Best ROC-AUC (0.9886):** Step 2.
**Best spam F1 (0.9044):** Step 1 and Step 3.

---

## 6. Model validation

### 6.1 5-fold cross-validation (training set, n=4,457)

StratifiedKFold, 5 splits, shuffle, seed 42. Pipelines re-fit TF-IDF +
Random Forest inside each fold on the pre-cleaned training text (cleaning is
deterministic per message, so no leakage). Full table: `outputs/tables/cv_table.csv`.

| Model | CV Accuracy mean ± std | CV Accuracy scores | CV F1 mean ± std | CV F1 scores |
|---|---|---|---|---|
| Step 1 | 0.9746 ± 0.0042 | 0.9709, 0.9798, 0.9686, 0.9776, 0.9764 | 0.8959 ± 0.0195 | 0.8796, 0.9189, 0.8667, 0.9083, 0.9058 |
| Step 2 | 0.9762 ± 0.0066 | 0.9686, 0.9854, 0.9686, 0.9798, 0.9787 | 0.9027 ± 0.0295 | 0.8704, 0.9427, 0.8667, 0.9182, 0.9156 |
| Step 3 | 0.9773 ± 0.0055 | 0.9686, 0.9843, 0.9742, 0.9787, 0.9809 | 0.9079 ± 0.0244 | 0.8692, 0.9381, 0.8930, 0.9140, 0.9251 |
| Step 4 | 0.9776 ± 0.0044 | 0.9720, 0.9854, 0.9753, 0.9776, 0.9776 | 0.9095 ± 0.0190 | 0.8858, 0.9427, 0.8981, 0.9091, 0.9115 |

**Reading:** CV accuracy (0.9746–0.9776) matches the test accuracy
(0.9695–0.9767) closely, so the test numbers are not a lucky split. In CV,
Step 4 is actually the best (F1 0.9095) even though it is third on the test
set — the four steps are within noise of each other. CV F1 (~0.90) is well
below CV accuracy (~0.98) because the spam class is small and harder.

### 6.2 Confusion matrices (test set, n=1,115; rows = true, columns = predicted)

| Model | [[TN, FP], [FN, TP]] |
|---|---|
| Step 1 | [[966, 0], [26, 123]] |
| Step 2 | [[966, 0], [34, 115]] |
| Step 3 | [[966, 0], [26, 123]] |
| Step 4 | [[966, 0], [27, 122]] |

Chart: `outputs/figures/confusion_matrices.png`.
No model ever produces a false positive: every ham message is classified
correctly. All errors are false negatives — spam messages missed (26–34 of 149).

### 6.3 ROC-AUC

| Model | ROC-AUC |
|---|---|
| Step 1 | 0.9848 |
| Step 2 | **0.9886** |
| Step 3 | 0.9867 |
| Step 4 | 0.9806 |

Chart: `outputs/figures/roc_curves.png`. All models are far above chance
(0.5) and close to each other; Step 2 ranks spam best even though its 0.5
threshold accuracy is the worst — a reminder that accuracy and ranking are
different things.

### 6.4 Classification report (test set)

Full table: `outputs/tables/classification_report.csv`.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Step 1 | Ham | 0.9738 | 1.0000 | 0.9867 | 966 |
| Step 1 | Spam | 1.0000 | 0.8255 | 0.9044 | 149 |
| Step 2 | Ham | 0.9660 | 1.0000 | 0.9827 | 966 |
| Step 2 | Spam | 1.0000 | 0.7718 | 0.8712 | 149 |
| Step 3 | Ham | 0.9738 | 1.0000 | 0.9867 | 966 |
| Step 3 | Spam | 1.0000 | 0.8255 | 0.9044 | 149 |
| Step 4 | Ham | 0.9728 | 1.0000 | 0.9862 | 966 |
| Step 4 | Spam | 1.0000 | 0.8188 | 0.9004 | 149 |

**Key weakness:** spam recall is only 0.77–0.83. The models miss 17–23% of
real spam. For a spam filter, that is the number that matters most — missed
spam reaches the inbox.

### 6.5 Learning curve (Step 1, best model)

Chart: `outputs/figures/learning_curve_best.png`. 3-fold CV, F1 scoring.

| Training size | Train F1 | Validation F1 |
|---|---|---|
| 297 | 1.0000 | 0.2276 |
| 965 | 1.0000 | 0.7487 |
| 1,634 | 1.0000 | 0.8214 |
| 2,302 | 1.0000 | 0.8594 |
| 2,971 | 1.0000 | 0.8858 |

Training F1 is 1.0 at every size — the Random Forest memorises the training
set. Validation F1 rises steeply with more data and is still climbing at the
largest size, so more training data would help a little more.

### 6.6 Top features (Random Forest importance, Step 1)

Full table: `outputs/tables/top_features.csv`. Chart: `outputs/figures/top_features.png`.

| Rank | Word | Importance |
|---|---|---|
| 1 | Call | 0.0255 |
| 2 | www | 0.0247 |
| 3 | FREE | 0.0175 |
| 4 | claim | 0.0172 |
| 5 | Txt | 0.0165 |
| 6 | To | 0.0137 |
| 7 | txt | 0.0132 |
| 8 | mobile | 0.0130 |
| 9 | call | 0.0129 |
| 10 | STOP | 0.0127 |

Case matters: "Call", "FREE", "Txt", "STOP" (capitalised forms) rank above
their lowercase twins — the same reason Step 1 beats Step 2. The top words
are exactly the spam markers found in EDA 19 and EDA 26.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (21 files)

| File | Content |
|---|---|
| `eda04_label_balance.png` | Label bar chart (4,825 ham vs 747 spam) |
| `eda06_length_by_label.png` | Character and word-count histograms by label |
| `eda08_char_length_hist.png` | Character-length histogram, all messages |
| `eda09_word_count_hist.png` | Word-count histogram, all messages |
| `eda12_top_words_ham.png` | Top 20 words in ham |
| `eda13_top_words_spam.png` | Top 20 words in spam |
| `eda14_top_words_overall.png` | Top 20 words overall |
| `eda15_top_bigrams_ham.png` | Top 15 bigrams in ham |
| `eda16_top_bigrams_spam.png` | Top 15 bigrams in spam |
| `eda19_spam_markers.png` | Spam-marker patterns, % per class |
| `eda21_char_bins.png` | Spam rate by character-length band |
| `eda22_word_bins.png` | Spam rate by word-count band |
| `eda24_avg_word_length.png` | Mean word length by label |
| `eda27_char_length_box.png` | Boxplot, character length by label |
| `eda28_word_count_box.png` | Boxplot, word count by label |
| `eda29_length_vs_words.png` | Characters vs words scatter, coloured by label |
| `accuracy_comparison.png` | Accuracy bar chart, four steps |
| `confusion_matrices.png` | Confusion matrices, all four steps |
| `roc_curves.png` | ROC curves, all four steps |
| `learning_curve_best.png` | Learning curve, Step 1 (F1, 3-fold CV) |
| `top_features.png` | Top 20 words by Random Forest importance, Step 1 |

### Tables — `outputs/tables/` (18 files)

| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics of length columns |
| `target_distribution.csv` | Label counts and percentages |
| `word_count_by_label.csv` | Word-count describe() by label |
| `top_words_ham.csv` | Top 20 words in ham |
| `top_words_spam.csv` | Top 20 words in spam |
| `top_words_overall.csv` | Top 20 words overall |
| `top_bigrams_ham.csv` | Top 15 bigrams in ham |
| `top_bigrams_spam.csv` | Top 15 bigrams in spam |
| `spam_markers.csv` | 10 spam-marker patterns, counts and % by label |
| `spam_indicative_words.csv` | Top 20 words by spam rate (count ≥ 20) |
| `eda21_char_bins.csv` | Counts and spam rate by character-length band |
| `eda22_word_bins.csv` | Counts and spam rate by word-count band |
| `eda30_length_summary.csv` | Mean/median length stats by label |
| `model_comparison.csv` | Accuracy per step |
| `classification_report.csv` | Precision, recall, F1 per class, all four steps |
| `roc_auc.csv` | ROC-AUC per step |
| `cv_table.csv` | 5-fold CV accuracy and F1, all four steps |
| `top_features.csv` | Top 20 words by Random Forest importance, Step 1 |

### Other files in this folder

| File | Content |
|---|---|
| `sms-spam-detection.ipynb` | **The new notebook** — 46 cells (0 markdown, 46 code), executed, no errors |
| `daulet-aidarkhan-nlp-lab-3.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/04-sms-spam/` for audit only |
| `data/sms.tsv` | The dataset as loaded by the source (5,572 rows) |
| `data/spam.csv` | The Kaggle dataset download (`uciml/sms-spam-collection-dataset`, 5,572 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with graphs, how to run and the results table |

---

## 8. Limitations

1. **No source claim in the file to verify against.** The downloaded source
   file has no stored outputs; the 97.67% claim comes from the project brief.
   The re-run reproduces it exactly, which is the strongest check available,
   but it is not a comparison against a number printed by the author.
2. **Class imbalance.** Spam is only 13.41% of the data. Accuracy near 98%
   flatters the models — the honest numbers are spam recall (0.77–0.83) and
   spam F1 (~0.90).
3. **Spam recall is the weak point.** 26–34 of 149 test spam messages are
   missed. A filter that lets one in five spam messages through is not good
   enough for production use.
4. **The forest memorises the training set.** Training F1 is 1.0 at every
   learning-curve size. The model is overfit by construction; its test score
   survives only because the test messages share the same narrow vocabulary.
5. **Old, narrow data.** UK SMS from the 2000s, 5,572 messages, informal
   abbreviations ("u", "ur", "txt"). Modern spam (links, unicode tricks,
   new brands) looks different; results do not generalise to it.
6. **Duplicates kept.** 403 duplicate messages stay in the data, as in the
   source. Some identical texts appear in both train and test, which inflates
   the scores slightly.
7. **Single test split, no threshold tuning, no external test set.** The 0.5
   decision threshold was not tuned, and no separate collection was used to
   check the model. The 5-fold CV in Section 6.1 is the more honest estimate.
8. **Unigrams only, no character features.** TF-IDF word unigrams cannot see
   sub-word tricks ("fr33", "c1aim") or phone-number shapes except as tokens.
9. **Not a production filter.** This is a learning / portfolio notebook. It
   must not be used to filter real messages without much stronger validation.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 04-sms-spam-97

# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nltk, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  sms-spam-detection.ipynb \
  --output sms-spam-detection.ipynb \
  --ExecutePreprocessor.timeout=900
```

The notebook reads `data/sms.tsv` if present; if the file is missing it
downloads the data from
`https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv`
(the source notebook's own load URL). Running it regenerates all files
under `outputs/figures/` and `outputs/tables/`. Runtime is about 12 minutes
(mostly the 5-fold CV and the learning curve).

---

## 10. License / attribution

- **Source notebook** (daule7, Kaggle, published 2026-10-08):
  Apache License 2.0. Source: https://www.kaggle.com/code/daule7/daulet-aidarkhan-nlp-lab-3
- **Dataset:** SMS Spam Collection Dataset (UCI ML Repository, dataset 228).
  Kaggle copy: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
  (Kaggle reports its license as unknown).
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms as
  the source. If you reuse this notebook, please credit the original Kaggle
  author (daule7) and link the source notebook above.
