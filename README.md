# Fake News Detection System

A beginner-friendly NLP classification project using **TF-IDF** and **Logistic Regression** with a Streamlit interface.

## Features
- Text vectorization with unigram/bigram TF-IDF
- Binary REAL/FAKE classification
- Train/test split and classification report
- Interactive Streamlit demo

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Dataset and limitations
`data/news.csv` is a tiny, hand-written **synthetic demonstration dataset**. It is not suitable for real-world fact checking, research claims, or production decisions. The model may learn wording patterns rather than truth. Replace it with a properly licensed, representative, independently verified dataset before reporting meaningful performance.

## Project structure
- `data/news.csv` — demo training data
- `train.py` — trains and evaluates the pipeline
- `app.py` — Streamlit prediction interface
- `model.joblib` — generated after training (not committed)

## Suggested improvements
Add a larger sourced dataset, cross-validation, confusion matrix, error analysis, and links to independent fact-checking sources. Do not label an article as factually false based only on this model.
