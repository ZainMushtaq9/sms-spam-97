# SMS Spam Detection — SMS Spam Collection Dataset

Repo 04 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and validation.

Training and results are identical to the checked baseline (same split, seed 42,
same four cleaning steps, same TF-IDF + Random Forest pipeline). Only the
variable names were renamed consistently throughout the notebook, and a 30-cell
EDA plus validation (5-fold CV, ROC, learning curve, top features) were added.
No new models were added and nothing in the training pipeline was changed.

**Notebook format:** this notebook has **no markdown cells** — 46 code cells
only, with the 30 EDA cells marked by short `# EDA n` comments. All
explanation lives in `REPORT.md` and here.

- **Source notebook:** https://www.kaggle.com/code/daule7/daulet-aidarkhan-nlp-lab-3
- **Source author:** daule7 — published 2026-10-08 — License: Apache 2.0
- **Dataset:** SMS Spam Collection Dataset — 5,572 messages, `label` (ham/spam) + `message` text; ham 4,825 (86.59%), spam 747 (13.41%)
- **Notebook:** `sms-spam-detection.ipynb` (46 cells: 0 markdown, 46 code, executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, test set n=1,115, seed 42)

The downloaded source file has no stored outputs, so the claimed best accuracy
of 97.67% comes from the project brief, not from the file. Re-running the code
reproduces it exactly — Steps 1 and 3 both score 97.67%.

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | ROC-AUC |
|---|---|---|---|---|---|
| Step 1 (clean only) | **0.9767** | 1.0000 | 0.8255 | 0.9044 | 0.9848 |
| Step 2 (+ lowercase) | 0.9695 | 1.0000 | 0.7718 | 0.8712 | 0.9886 |
| Step 3 (+ stopwords) | **0.9767** | 1.0000 | 0.8255 | 0.9044 | 0.9867 |
| Step 4 (+ stemming) | 0.9758 | 1.0000 | 0.8188 | 0.9004 | 0.9806 |

5-fold CV (training set): Step 1 accuracy 0.9746 / F1 0.8959; Step 2 0.9762 /
0.9027; Step 3 0.9773 / 0.9079; Step 4 0.9776 / 0.9095. No ham message is ever
flagged as spam (0 false positives); the errors are all missed spam (26–34 of
149). Top signals: "Call", "www", "FREE", "claim", "Txt" — and case matters:
lowercasing alone drops accuracy to 96.95%.

## Graphs

![Label balance](outputs/figures/eda04_label_balance.png)

![Message length by label](outputs/figures/eda06_length_by_label.png)

![Top words in spam](outputs/figures/eda13_top_words_spam.png)

![Top words in ham](outputs/figures/eda12_top_words_ham.png)

![Spam-marker patterns](outputs/figures/eda19_spam_markers.png)

![Spam rate by message length](outputs/figures/eda21_char_bins.png)

![Accuracy comparison](outputs/figures/accuracy_comparison.png)

![Confusion matrices](outputs/figures/confusion_matrices.png)

![ROC curves](outputs/figures/roc_curves.png)

![Learning curve, Step 1](outputs/figures/learning_curve_best.png)

![Top features, Step 1](outputs/figures/top_features.png)

## What's inside

- `sms-spam-detection.ipynb` — clean notebook: 30 EDA code cells (EDA 1–EDA 30),
  preprocessing, 4 TF-IDF + Random Forest steps, validation (CV, confusion
  matrices, ROC, classification reports, learning curve, top features)
- `data/sms.tsv` — dataset as loaded by the source (5,572 rows); `data/spam.csv` — the Kaggle dataset download
- `outputs/figures/` — 21 PNG charts
- `outputs/tables/` — 18 CSV tables (model comparison, CV, classification report, dataset summary, …)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 04-sms-spam-97
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  sms-spam-detection.ipynb \
  --output sms-spam-detection.ipynb \
  --ExecutePreprocessor.timeout=900
```

Runs in about 12 minutes and regenerates `outputs/figures/` and `outputs/tables/`.

## License / attribution

Source notebook by daule7, Apache 2.0:
https://www.kaggle.com/code/daule7/daulet-aidarkhan-nlp-lab-3

Dataset: SMS Spam Collection Dataset (UCI ML Repository, dataset 228);
Kaggle copy: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
(Kaggle reports its license as unknown).

This reproduction is released under the same Apache 2.0 terms. Please credit
the original author when reusing it. This is a learning notebook, not a
production spam filter.
