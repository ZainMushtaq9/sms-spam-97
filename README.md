# SMS Spam Detection

End-to-end SMS spam classification on the SMS Spam Collection (5,572 messages: 4,825 ham, 747 spam). The work fixes three holes in the usual handling of this dataset: TF-IDF fitted inside the pipeline so test messages never shape the vocabulary, spam recall as the headline metric instead of accuracy alone, and an explicit check on messages containing words the model has never seen.

**Best model: Random Forest on nine hand-built spam-signal features only — 0.9883 accuracy, 0.9928 precision, 0.9195 spam recall, 0.9547 F1, 0.9845 ROC-AUC on the 1,115-message held-out test set.** Nine numbers per message (length, digits, uppercase ratio, URL/phone/money signs, trigger-word count, exclamation count) beat every TF-IDF model on F1. The hand features also hold up best on unseen vocabulary: 0.8525 spam recall on the 482 test messages (43.2%) containing words never seen in training, against 0.6230 for Naive Bayes on TF-IDF alone. Five-fold cross-validation agrees with the held-out test scores (Random Forest CV 0.9854 accuracy), so the models are not overfit. Final check on 3 held-out test messages: **3/3 correct** — the prize-bait spam caught at P(spam) = 0.813, the two real messages kept at P(spam) = 0.000 and 0.013.

## The gap

TF-IDF is usually fitted on the whole corpus before the split, so test messages shape the vocabulary and the reported scores are flattered. Accuracy hides the real failure — a missed spam and a blocked real message are not the same error. And nobody checks the words the model has never seen, even though spammers invent new words constantly.

## The innovation

- **Leakage-free text pipeline:** TF-IDF lives inside the pipeline, fitted on training messages only.
- **Nine hand-built spam-signal features** joined to TF-IDF (length, digits, uppercase ratio, URL/phone/money signs, trigger-word count, exclamation count).
- **Spam recall as the headline metric**, plus an explicit out-of-vocabulary check on test messages with never-seen words.

## Results

### Message length: a signal, not a detector

![Message length and word count distributions for ham vs spam](figures/fig-length-distributions.png)

Spam averages 138.7 characters and 23.9 words vs 71.5 characters and 14.3 words for ham — but some ham messages are long too.

### Held-out test results (n = 1,115)

| Model | Accuracy | Precision | Spam recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest (hand only) | 0.9883 | 0.9928 | 0.9195 | 0.9547 | 0.9845 |
| LogReg (TF-IDF + hand) | 0.9830 | 0.9452 | 0.9262 | 0.9356 | 0.9882 |
| LinearSVC (TF-IDF + hand) | 0.9776 | 0.9366 | 0.8926 | 0.9141 | 0.9611 |
| Naive Bayes (TF-IDF only) | 0.9740 | 1.0000 | 0.8054 | 0.8922 | 0.9878 |

5-fold cross-validation (training data only) agrees: Random Forest 0.9854 accuracy / 0.9436 F1 / 0.9115 spam recall; LogReg 0.9829 / 0.9347 / 0.9080.

### Confusion matrices

![Confusion matrices for all four models on the held-out test set](figures/fig-confusion-matrices.png)

The random forest makes only 1 false positive (a blocked real message) and 12 false negatives (missed spam) out of 1,115 messages.

## How to run

1. Place the data file `sms.tsv` (tab-separated, columns `label` and `message`) next to the notebook.
2. Install the dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.
3. Open `04-sms-spam-github.ipynb` and run all cells top to bottom. The split is 80/20 stratified with `random_state=42`; re-running regenerates the tables and figures above.

See [REPORT.md](REPORT.md) for the full analysis: methodology, dataset details, the unseen-words check, validation, and future plan.
