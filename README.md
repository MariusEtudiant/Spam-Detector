# SMS spam detection: text features and seven classifiers

Classifies 5,572 SMS messages as spam or legitimate (SMS Spam Collection, 13.4% spam). The
notebook goes from exploratory analysis to a comparison of seven models on the same split.

## Results (test set)

| Model | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|
| **SVM** | **0.942** | **0.956** | **0.949** | **0.997** |
| XGBoost | 0.948 | 0.941 | 0.945 | 0.993 |
| Logistic regression | 0.920 | 0.934 | 0.927 | 0.994 |
| KNN | 0.932 | 0.904 | 0.918 | 0.970 |
| Decision tree | 0.919 | 0.912 | 0.915 | 0.959 |
| Naive Bayes | 1.000 | 0.816 | 0.899 | 0.983 |
| Random forest | 1.000 | 0.029 | 0.057 | 0.979 |

The random forest is a useful warning on an imbalanced dataset: its ROC AUC is high (0.979), so it
ranks messages well, but at the default 0.5 threshold it flags almost no spam (recall 3%). Accuracy
alone (87%) would hide this; the comparison is made on F1 and recall.

## Method

1. **Exploration:** class balance, message length and structure, most frequent words per class.
2. **Cleaning:** duplicates, tokenisation, stop-word removal.
3. **Linguistic analysis:** part-of-speech tagging and named entities, to compare the structure of
   spam (imperatives, numbers, "call", "free") with conversational messages.
4. **Features:** TF-IDF on the text, combined with five structural features (length, punctuation, digits, capitals, word count).
5. **Models:** seven classifiers trained and evaluated on the same train/test split, with confusion
   matrices and ROC AUC.

## Run

```bash
pip install pandas numpy scikit-learn xgboost nltk spacy matplotlib seaborn
jupyter notebook Marius_Casamian_TP_SPAM_L3IA_cm22205773.ipynb
```

The dataset (`spam_dataset.csv`, the public SMS Spam Collection) is not included. Course project,
Bachelor's degree in AI, Université Côte d'Azur (April 2025); the notebook is in French.
