import sys
sys.path.append('../shared')

import csv
import time
from collections import Counter
from classifier_st import STClassifier
from emotion_data import load_csv
from quote_scraper import get_quote
from sarcasm import detect_sarcasm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

vader = SentimentIntensityAnalyzer()

# Import detection functions from agent
from agent_eng import (
    detect_emoji_emotion,
    detect_punctuation_signals,
    detect_word_choice,
    detect_length_signals,
    EMOTION_EMOJI,
)

def generate_explanation(text,emotion,method): 
    if method == 'emoji': 
        return f'Emoji in text directly signals {emotion.lower()}'
    
    if method == 'sarcasm':
        return f"Sarcasm detected — real emotion flipped to {emotion.lower()}"

    if method == 'punctuation':
        if sum(1 for w in text.split() if w.isupper() and len(w) > 1) >= 2:
            return f"All-caps words indicate strong {emotion.lower()}"
        if text.count('!') >= 3:
            return f"Excessive exclamation marks signal {emotion.lower()}"
        if text.count('...') >= 1:
            return f"Trailing ellipsis suggests {emotion.lower()}"
        if text.count('?') >= 2:
            return f"Multiple question marks indicate {emotion.lower()}"

    if method == 'vader':
        scores   = vader.polarity_scores(text)
        compound = round(scores['compound'], 2)
        if compound <= -0.6:
            return f"Strong negative sentiment (score: {compound}) → {emotion.lower()}"
        if compound >= 0.6:
            return f"Strong positive sentiment (score: {compound}) → {emotion.lower()}"
        return f"Moderate sentiment (score: {compound}) → {emotion.lower()}"

    if method == 'length':
        words = len(text.split())
        if words <= 3:
            return f"Very short message ({words} words) — dismissive tone → {emotion.lower()}"
        return f"Long message ({words} words) — venting pattern → {emotion.lower()}"

    if method == 'classifier':
        return f"Sentence Transformer semantic analysis → {emotion.lower()}"

    return f"Detected as {emotion.lower()}"

def analyse_text(text, model):
    """
    Run full detection pipeline on a single text.
    Returns (emotion, confidence, method)
    """
    # 0. Sarcasm
    is_sarcastic, flipped = detect_sarcasm(text)
    if is_sarcastic:
        return flipped, 90.0, 'sarcasm'

    # 1. Emoji
    emotion = detect_emoji_emotion(text)
    if emotion:
        return emotion, 99.0, 'emoji'

    # 2. Punctuation
    emotion = detect_punctuation_signals(text)
    if emotion:
        return emotion, 85.0, 'punctuation'

    # 3. VADER
    emotion = detect_word_choice(text)
    if emotion:
        return emotion, 80.0, 'vader'

    # 4. Length
    emotion = detect_length_signals(text)
    if emotion:
        return emotion, 75.0, 'length'

    # 5. Classifier
    emotion, confidence, _ = model.predict_with_confidence(text)
    return emotion, confidence, 'classifier'


def process_batch(input_path, output_path, text_column='content', limit=500,include_quotes=False,):
    """
    Process a CSV file row by row and save results.
    """
    print('Loading model...')
    train_data = load_csv('emotions_balanced.csv')
    model      = STClassifier()
    model.train(train_data)
    print('Model ready.\n')

    results = []
    errors  = 0
    start   = time.time()

    with open(input_path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    if limit:
        rows = rows[:limit]

    total = len(rows)
    print(f'Processing {total} rows...\n')

    for i, row in enumerate(rows):
        text = row.get(text_column, '').strip()
        if not text:
            continue

        try:
            emotion, confidence, method = analyse_text(text, model)
            emoji       = EMOTION_EMOJI.get(emotion, '')
            explanation = generate_explanation(text, emotion, method)  # ← add this

            quote_text   = ''
            quote_author = ''
            if include_quotes:
                quote        = get_quote(emotion, text)
                quote_text   = quote['text']   if quote else ''
                quote_author = quote['author'] if quote else ''

            results.append({
                'text':        text,
                'emotion':     emotion,
                'emoji':       emoji,
                'confidence':  round(confidence, 1),
                'method':      method,
                'explanation': explanation,
                'quote':       quote_text,
                'author':      quote_author,
                'true_label':  row.get('sentiment', ''),
            })

        except Exception as e:
            errors += 1
            continue

        # Progress every 50 rows
        if (i + 1) % 50 == 0:
            elapsed   = time.time() - start
            rate      = (i + 1) / elapsed
            remaining = (total - i - 1) / rate
            print(f'  {i+1}/{total} — {remaining:.0f}s remaining')

    # Save results
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'text', 'emotion', 'emoji', 'confidence',
            'method', 'explanation', 'quote', 'author', 'true_label'
        ])
        writer.writeheader()
        writer.writerows(results)

    elapsed = time.time() - start
    print(f'\n✅ Done! {len(results)} rows in {elapsed:.1f}s')
    print(f'   Errors skipped: {errors}')
    print(f'   Saved to: {output_path}')

    # Summary
    counts = Counter(r['emotion'] for r in results)
    print('\nEmotion distribution:')
    for emotion, count in counts.most_common():
        pct = count / len(results) * 100
        bar = '█' * int(pct // 2)
        print(f'  {emotion:<10} {count:>4} ({pct:.1f}%)  {bar}')


if __name__ == '__main__':
    process_batch(
        input_path  = 'tweet_emotions.csv',
        output_path = 'results.csv',
        text_column = 'content',
        limit      = 100,    # start small — 100 tweets first
    )