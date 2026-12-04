# Multi-Signal Emotion Detection Agent

A Python pipeline that detects emotion in text by combining three signals:
RoBERTa sarcasm detection, 
VADER sentiment scoring,
a Sentence Transformer classifier.

## What it does
- Takes text input and returns a predicted emotion.
- Handles sarcasm by checking it first, so sarcastic text isn't read literally.
- Runs as a Flask API, with a batch mode that processes a CSV file.

## Dataset
12,159 labelled sentences across 9 emotions (love, surprise, sadness, fear,
guilt, anger, joy, shame, disgust). Classes capped at 1,500 sentences each
where available.

## Results
Evaluated on a stratified 80/20 split of 12,159 labelled sentences
(9,727 train, 2,432 test) across 9 emotions.

- Accuracy: 56.8% (chance level ≈ 11%)
- Macro F1: 0.56
- Best class: LOVE (F1 0.64). Weakest: FEAR (F1 0.37, recall 0.28).

These figures cover the Sentence Transformer centroid classifier only,
not the full RoBERTa + VADER cascade.

## Limitations
- Nearest-centroid classification on `all-MiniLM-L6-v2` embeddings is a simple baseline.
- Similar emotions (e.g. joy and love) overlap and are often confused.
- Not evaluated on sarcasm-heavy text.

## Tech used
Python, Flask, scikit-learn, Transformers (RoBERTa), Sentence-Transformers, VADER

## How to run
1. Install the libraries: `pip install -r requirements.txt`
2. Start the API: `python app.py`  
3. For batch mode: `python batch_processor.py tweet_emotions.csv emotions_balanced.csv`

## Limitations
- WRITE ONE HONEST LIMITATION, e.g. tested on a small dataset.
