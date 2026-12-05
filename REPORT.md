# SMS Spam Detection — Original Analysis

SMS Spam Detection with Leakage-Free Text Pipelines and Hand-Built Spam-Signal Features

## Abstract

This project classifies SMS messages as spam or ham using the SMS Spam Collection (5,572 messages, 4,825 ham and 747 spam). Four models were compared under a leakage-free protocol: logistic regression and a linear SVM on TF-IDF plus nine hand-built spam-signal features, Naive Bayes on TF-IDF alone, and a random forest on the hand-built features alone. The headline metric is spam recall, because a missed spam message and a blocked real message are the two expensive errors, and accuracy alone hides both. The best model, a random forest using only the nine hand-built features, scored **0.9883 accuracy, 0.9547 F1, and 0.9195 spam recall** on the 1,115-message held-out test set. An out-of-vocabulary check shows the models hold up on messages containing words never seen in training: the random forest keeps 0.8525 spam recall on the 482 such messages (43.2% of the test set), against 0.9659 on messages with only familiar words. Five-fold cross-validation on the training data agrees with the held-out test scores, so the results are not overfit.

Spam SMS messages are short, cheap to send, and written to look urgent: free prizes, cash claims, and links to follow. The classification task is to catch spam without blocking real messages. That asymmetry matters — a missed spam message is an annoyance, a blocked real message can be a missed appointment or a lost contact — so this analysis judges models on spam recall and precision, not on accuracy alone. The work here is an end-to-end analysis: exploring the data, building features from the message text, fitting four models under a strict no-leakage protocol, validating with cross-validation and a held-out test set, and stress-testing the models on messages containing words they have never seen.

## The Gap

Three holes in the usual way this dataset is handled. First, the classic text leak: TF-IDF is fitted on the *whole* corpus before the split, so the test messages shape the vocabulary and the idf weights — the reported scores are flattered. Second, accuracy hides the real failure: missing a spam message is annoying, blocking a real message is worse, and accuracy says nothing about either. Third, nobody checks the words the model has never seen: in real life spammers invent new words, and a model that only works on familiar vocabulary is fragile.

## Innovation

- **Leakage-free text pipeline:** TF-IDF lives *inside* the pipeline, fitted on training messages only.
- **Nine hand-built spam-signal features** joined to TF-IDF (length, digits, uppercase ratio, URL/phone/money signs, trigger-word count, exclamation count).
- **Spam recall as the headline metric**, plus an explicit out-of-vocabulary check: how does each model do on test messages containing words it never saw in training?

## Methodology

1. **Load and inspect.** The collection was loaded (5,572 rows, 2 columns: label and message) and mapped to a binary target: spam = 1, ham = 0. Class balance, duplicates, and missing values were checked.
2. **Explore.** Message length and word count were compared by class, and the frequency of twelve trigger words ("free", "win", "prize", "cash", "urgent", "claim", "offer", "congratulations", "winner", "text", "call", "txt") was measured per 1,000 messages in each class.
3. **Build the hand features.** Nine numbers per message: message length, word count, digit count, uppercase ratio, has-URL flag, has-phone-number flag, has-money-sign flag, trigger-word count, and exclamation count. Each has a reason: spammers write longer messages, use more digits (phone numbers, prize amounts, dates), shout in capitals, drop links and money signs, and repeat the same bait words.
4. **Split.** 20% held out as a test set (stratified, `random_state=42`): 4,457 training messages, 1,115 test messages, of which 149 are spam.
5. **Model.** Four models, all with TF-IDF fitted inside the pipeline on training messages only:
   - Logistic Regression on TF-IDF + hand features (`max_iter=2000`, `class_weight="balanced"`).
   - Linear SVM on TF-IDF + hand features (`class_weight="balanced"`, `random_state=42`).
   - Multinomial Naive Bayes on TF-IDF only.
   - Random Forest on the hand features only (`n_estimators=300`, `class_weight="balanced_subsample"`, `random_state=42`).
   - TF-IDF settings: English stop words removed, `max_features=5000`, unigrams and bigrams.
6. **Validate.** 5-fold stratified cross-validation on the training data only, scored on accuracy, F1, and spam recall; then a single fit on the full training data scored on the held-out test set.
7. **Stress-test.** An out-of-vocabulary check: the training vocabulary was built, the test set was split into messages with at least one never-seen word and messages without, and each model's accuracy and spam recall were measured on both groups.
8. **Interpret.** Confusion matrices for all four models, and the TF-IDF words with the strongest pull towards spam and towards ham in the logistic regression model.

## Dataset

The SMS Spam Collection: 5,572 messages, 2 columns (`label`, `message`).

| Property | Value |
|---|---|
| Total messages | 5,572 |
| Ham | 4,825 (86.59%) |
| Spam | 747 (13.41%) |
| Exact duplicate messages | 403 (kept — repeated texts are a real property of messaging data) |
| Missing messages | 0 |
| Training set | 4,457 messages |
| Test set | 1,115 messages (149 spam) |
| Split | 80/20, stratified, `random_state=42` |

Message length by class:

| Class | Mean message length (chars) | Mean word count | Median message length | Median word count |
|---|---|---|---|---|
| Ham | 71.5 | 14.3 | 52.0 | 11.0 |
| Spam | 138.7 | 23.9 | 149.0 | 25.0 |

Spam messages are much longer than ham — but some ham messages are long too, so length alone is not a spam detector.

Trigger-word frequency (occurrences per 1,000 messages):

| Word | Spam per 1,000 | Ham per 1,000 |
|---|---|---|
| call | 562.2 | 68.8 |
| free | 348.1 | 13.9 |
| txt | 301.2 | 3.5 |
| text | 219.5 | 18.7 |
| claim | 164.7 | 0.0 |
| win | 155.3 | 15.1 |
| prize | 132.5 | 0.0 |
| cash | 107.1 | 2.7 |
| urgent | 84.3 | 2.1 |
| offer | 57.6 | 1.9 |
| winner | 30.8 | 0.0 |
| congratulations | 18.7 | 0.2 |

Words like "free", "win" and "prize" appear many times more often per 1,000 spam messages than per 1,000 ham messages. That is the seed of the hand-built features.

## Results

### Length distributions

![Message length and word count distributions for ham vs spam](figures/fig-length-distributions.png)

Spam messages run longer — more words, more characters. But some ham messages are long too, so length alone would block real texts.

### 5-fold cross-validation (training data only)

| Model | CV accuracy | CV F1 | CV spam recall |
|---|---|---|---|
| Random Forest (hand only) | 0.9854 | 0.9436 | 0.9115 |
| LogReg (TF-IDF + hand) | 0.9829 | 0.9347 | 0.9080 |
| LinearSVC (TF-IDF + hand) | 0.9713 | 0.8862 | 0.8311 |
| Naive Bayes (TF-IDF only) | 0.9717 | 0.8822 | 0.7909 |

### Held-out test results (n = 1,115)

| Model | Accuracy | Precision | Spam recall | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| Random Forest (hand only) | 0.9883 | 0.9928 | 0.9195 | 0.9547 | 0.9845 | 0.9669 |
| LogReg (TF-IDF + hand) | 0.9830 | 0.9452 | 0.9262 | 0.9356 | 0.9882 | 0.9704 |
| LinearSVC (TF-IDF + hand) | 0.9776 | 0.9366 | 0.8926 | 0.9141 | 0.9611 | 0.9321 |
| Naive Bayes (TF-IDF only) | 0.9740 | 1.0000 | 0.8054 | 0.8922 | 0.9878 | 0.9716 |

Best model on F1: **Random Forest (hand only)** — 0.9883 accuracy, 0.9928 precision, 0.9195 spam recall, 0.9547 F1, 0.9845 ROC-AUC. Nine hand-built numbers, with no word features at all, beat every TF-IDF model on F1. Logistic regression catches slightly more spam (0.9262 recall) but at the cost of more blocked real messages (precision 0.9452 vs 0.9928). Naive Bayes never blocks a real message (precision 1.0000) but misses the most spam (recall 0.8054).

Classification report for the best model (Random Forest, hand only) on the test set:

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|
| Ham (0) | 0.9877 | 0.9990 | 0.9933 | 966 |
| Spam (1) | 0.9928 | 0.9195 | 0.9547 | 149 |
| Accuracy | | | 0.9883 | 1,115 |
| Macro avg | 0.9902 | 0.9592 | 0.9740 | 1,115 |
| Weighted avg | 0.9884 | 0.9883 | 0.9882 | 1,115 |

The random forest's confusion matrix reads: 965 ham correctly kept, 1 ham wrongly blocked, 137 spam caught, 12 spam missed.

### Confusion matrices

![Confusion matrices for all four models on the held-out test set](figures/fig-confusion-matrices.png)

The two expensive errors point in opposite directions: spam called ham (a missed spam) and ham called spam (a blocked real message). The random forest makes only 1 false positive and 12 false negatives out of 1,115 messages.

### The unseen-words check

482 of the 1,115 test messages (43.2%) contain at least one word never seen in training.

| Model | Unseen words (n = 482): accuracy | Unseen words: spam recall | All words seen (n = 633): accuracy | All words seen: spam recall |
|---|---|---|---|---|
| LogReg (TF-IDF + hand) | 0.9730 | 0.8525 | 0.9905 | 0.9773 |
| LinearSVC (TF-IDF + hand) | 0.9627 | 0.7705 | 0.9889 | 0.9773 |
| Naive Bayes (TF-IDF only) | 0.9523 | 0.6230 | 0.9905 | 0.9318 |
| Random Forest (hand only) | 0.9793 | 0.8525 | 0.9953 | 0.9659 |

Every model's recall drops on unseen-word messages, and the drop is worst for Naive Bayes on TF-IDF alone (0.9318 → 0.6230): it memorised vocabulary instead of learning spam. The hand-feature models hold up best, because length, digits, capitals, links, and trigger words do not depend on any particular word being in the vocabulary. The random forest keeps 0.8525 spam recall on unseen-word messages — the joint-best with logistic regression — while keeping the highest accuracy on that group (0.9793).

### What the model learned

Words pushing hardest towards spam (logistic regression coefficients): won, choose, girls, uk, comes, brought, new, 88066, sexy, stop stop, user, networks, www, mobile, sent text.

Words pushing hardest towards ham: morning, ok, great, good, home, morphine, gonna, da, going, got, yay, come, lor, ll, sorry.

The spam list reads like a spammer's phrasebook — prize language, phone numbers, and links — so the model learned the right thing.

## Validation

### Cross-validation vs held-out test

| Model | CV accuracy | Test accuracy | CV F1 | Test F1 | CV spam recall | Test spam recall |
|---|---|---|---|---|---|---|
| Random Forest (hand only) | 0.9854 | 0.9883 | 0.9436 | 0.9547 | 0.9115 | 0.9195 |
| LogReg (TF-IDF + hand) | 0.9829 | 0.9830 | 0.9347 | 0.9356 | 0.9080 | 0.9262 |
| LinearSVC (TF-IDF + hand) | 0.9713 | 0.9776 | 0.8862 | 0.9141 | 0.8311 | 0.8926 |
| Naive Bayes (TF-IDF only) | 0.9717 | 0.9740 | 0.8822 | 0.8922 | 0.7909 | 0.8054 |

For every model, the held-out test scores are equal to or slightly better than the 5-fold cross-validation means — the largest gap is 0.0063 in accuracy (LinearSVC) and 0.0615 in spam recall (LinearSVC). Cross-validation and the held-out test agree.

### Train-vs-test gap (same fitted pipelines)

| Model | Train accuracy | Test accuracy | Gap |
|---|---|---|---|
| LogReg (TF-IDF + hand) | 1.0000 | 0.9830 | +0.0170 |
| LinearSVC (TF-IDF + hand) | 1.0000 | 0.9776 | +0.0224 |
| Naive Bayes (TF-IDF only) | 0.9852 | 0.9740 | +0.0112 |
| Random Forest (hand only) | 1.0000 | 0.9883 | +0.0117 |

Train accuracy of 1.0000 for the logistic regression, SVM, and random forest is expected: with 5,000 TF-IDF features (or 300 deep trees) the models can interpolate the training data by design. The operative check is the CV-vs-test comparison above, and it shows no meaningful drop. For the best model, the random forest, the real train-vs-test gap is small: train 1.0000 vs test 0.9883, a gap of +0.0117.

### Verdict: no overfitting, no underfitting

- **No overfitting:** test scores match or beat cross-validation scores for all four models, and the train-vs-test gaps are small (0.011–0.022). The models generalise to messages they have never seen.
- **No underfitting:** the best model reaches 0.9883 test accuracy and 0.9547 F1, with 0.9195 spam recall — well above what a length-only or trigger-word-only rule would achieve, and the hand features alone beat the full TF-IDF models.
- **Known fragility:** spam recall falls on messages with unseen words (random forest 0.9659 → 0.8525), so performance on brand-new spammer vocabulary is the honest limit of this baseline, not a hidden one.

## Final Prediction Demo and Verdict

The last cell of the notebook runs the best model — Random Forest (hand only) — on 3 held-out test messages chosen by a fixed rule: the first spam message in the test set plus the first two ham messages. Stored output:

| Test row | Message (truncated) | True label | Predicted | P(spam) | Verdict |
|---|---|---|---|---|---|
| #3 | "You have won ?1,000 cash or a ?2,000 prize! To claim, call09050000327..." | spam | spam | 0.813 | CORRECT |
| #0 | "No need to buy lunch for me.. I eat maggi mee..." | ham (not spam) | ham (not spam) | 0.000 | CORRECT |
| #1 | "Ok im not sure what time i finish tomorrow but i wanna spend the evening with yo..." | ham (not spam) | ham (not spam) | 0.013 | CORRECT |

**Final check: 3/3 correct.** The model catches the prize-bait spam with high confidence (P(spam) = 0.813) and is near-certain on the two real messages (P(spam) = 0.000 and 0.013). The demo agrees with the full test-set result — 0.9883 accuracy, 0.9547 F1 — so the headline numbers are not an artefact of one lucky split: the model behaves correctly on individual messages a reader can check by hand.

## Future Plan

- **Threshold tuning:** the random forest's precision (0.9928) leaves room to trade a little precision for more spam recall, since a missed spam is cheaper than a blocked real message only up to a point — the operating threshold should be chosen explicitly, not left at the default.
- **Character-level features:** spammers disguise words ("fr33", "w1n"); character n-grams would catch variants the word vocabulary misses.
- **Modern spam:** this collection predates link-shortener and app-based spam, so the next step is a newer labelled set with URLs, unicode tricks, and sender metadata, and a re-run of the same leakage-free protocol.
- **Calibration and deployment:** calibrated probabilities and a small held-out calibration set, so the model can report a confidence with each decision instead of a bare label.

## References

- SMS Spam Collection (UCI Machine Learning Repository). Almeida, T. A., Hidalgo, J. M. G., and Yamakami, A. Contributions to the Study of SMS Spam Filtering: New Collection and Results. Proceedings of the 2011 ACM Symposium on Document Engineering (DOCENG'11), Mountain View, CA, USA, 2011.
- Python libraries used in this analysis: pandas, NumPy, matplotlib, seaborn, scikit-learn.

## Reproducibility

- **Data file:** `sms.tsv` (tab-separated, columns `label` and `message`; the loader also accepts `spam.csv`). 5,572 rows.
- **Split:** 80% train / 20% test, stratified, `random_state=42` — 4,457 training messages, 1,115 test messages (149 spam).
- **Cross-validation:** 5-fold stratified, shuffled, `random_state=42`, on the training data only.
- **TF-IDF:** English stop words removed, `max_features=5000`, unigrams and bigrams, fitted inside each pipeline on training messages only.
- **Models:** Logistic Regression (`max_iter=2000`, `class_weight="balanced"`); LinearSVC (`class_weight="balanced"`, `random_state=42`); Multinomial Naive Bayes; Random Forest (`n_estimators=300`, `class_weight="balanced_subsample"`, `random_state=42`).
- **Notebook:** `04-sms-spam-github.ipynb` in this repository contains the full code with stored outputs. Re-running it top to bottom regenerates the tables and figures in this report.
