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
Evaluated on ~1,000 online text samples.
- Accuracy: YOUR NUMBER
- F1 score: YOUR NUMBER

## Tech used
Python, Flask, scikit-learn, Transformers (RoBERTa), Sentence-Transformers, VADER

## How to run
1. Install the libraries: `pip install -r requirements.txt`
2. Start the API: `python app.py`  (use your real file name)
3. For batch mode: `python batch.py input.csv`  (use your real file name)

## Limitations
- WRITE ONE HONEST LIMITATION, e.g. tested on a small dataset.
