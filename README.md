# Multilingual Language Detection

Machine learning system that automatically identifies the language of a given text input, trained to classify text across 20 languages using character-level TF-IDF features and a neural network.

## Results

**Test accuracy: 97.65%**

| Metric | Score |
|---|---|
| Accuracy | 97.65% |
| Macro avg F1 | 0.98 |
| Weighted avg F1 | 0.98 |

Per-language performance was consistently strong (F1 ≥ 0.94 for nearly every language), with two notable exceptions:
- **Turkish** had the lowest precision (0.81) despite high recall (0.99) — the model over-predicts Turkish, likely confusing it with other languages that share similar character patterns.
- **Latin** had the lowest F1 (0.94) among the majority of languages.

<img width="574" height="516" alt="image" src="https://github.com/user-attachments/assets/454687af-8f6e-4273-aec6-0cdc95fab5bb" />


## A real limitation (not hidden)

The training set's top 20 languages by sample count didn't include English. When tested on an English sentence outside the dataset ("This project demonstrates automatic language detection..."), the model predicted **Latin** instead — likely because English and Latin share the same script and no closer match existed in the label set. This is a useful, honest illustration of a core ML limitation: a model can only predict classes it was trained on, and out-of-distribution inputs get mapped to the nearest available class rather than flagged as unknown.

## Example predictions (on unseen sentences)

| Input | Predicted |
|---|---|
| "Ceci est un exemple simple pour détecter la langue automatiquement." | French ✓ |
| "Este es un ejemplo sencillo para identificar el idioma de una frase." | Spanish ✓ |
| "Dit is een eenvoudig voorbeeld om de taal van een zin te herkennen." | Dutch ✓ |
| "Это простой пример для определения языка предложения." | Russian ✓ |
| "यह वाक्य भाषा पहचान प्रणाली का परीक्षण करने के लिए है।" | Hindi ✓ |
| "これは言語検出モデルをテストするための例文です。" | Japanese ✓ |
| "这是一个用于测试语言识别模型的示例句子。" | Chinese ✓ |
| "This project demonstrates automatic language detection..." | Latin ✗ (English not in training labels) |

## Dataset

- 22,000 text samples across languages including Estonian, Swedish, Thai, Tamil, Dutch, Chinese, French, Hindi, Japanese, Korean, Latin, Persian, Portuguese, Pushto, Romanian, Russian, Spanish, Turkish, Urdu, and Indonesian
- Filtered to the top 20 languages by sample count, 1,000 samples per language after balancing

## Pipeline

1. **Cleaning** — lowercased text, normalized whitespace, stripped punctuation while preserving all scripts (Latin, Cyrillic, Devanagari, CJK, etc.)
2. **Feature extraction** — character-level TF-IDF with n-grams of length 1-3 (5,000 max features). Character n-grams work better than word-level features for language ID since they capture script and spelling patterns independent of vocabulary size.
3. **Model** — simple feedforward neural network (Dense 128 → softmax over 20 classes)
4. **Evaluation** — accuracy, per-class precision/recall/F1, confusion matrix
5. **Real-world testing** — manual predictions on hand-written sentences in 10 different languages

## Tech stack

Python · TensorFlow/Keras · scikit-learn · pandas · matplotlib

## Project structure

```
Multilingual-Language-Detection/
├── Multilingual_Language_Detection.ipynb   # Full pipeline
├── requirements.txt                         # Dependencies
├── assets/                                  # Confusion matrix and charts
└── README.md
```

## How to run

```bash
git clone https://github.com/Aastha912/Multilingual-Language-Detection.git
cd Multilingual-Language-Detection
pip install -r requirements.txt
jupyter notebook Multilingual_Language_Detection.ipynb
```
Note: built for Google Colab (uses `google.colab.files.upload()`) — replace that cell with `pd.read_csv("dataset.csv")` after downloading the dataset locally.

## What I'd improve next

- Add English (and other common languages missing from the top-20 cut) to the training set so the model can actually recognize it instead of misclassifying it as Latin
- Add an "unknown/low-confidence" threshold so the model can flag inputs it's unsure about instead of always forcing a prediction
- Investigate the Turkish over-prediction issue with a closer look at the confusion matrix

## Author

Aastha ([GitHub](https://github.com/Aastha912))
