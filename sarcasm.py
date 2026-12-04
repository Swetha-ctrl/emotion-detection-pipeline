from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

vader = SentimentIntensityAnalyzer()

# Load pretrained sarcasm detector
# Trained on Reddit + Twitter sarcasm datasets — no manual lists needed
print('Loading sarcasm detector...')
sarcasm_detector = pipeline(
    'text-classification',
    model='cardiffnlp/twitter-roberta-base-irony',
    max_length=512,
    truncation=True,
)
print('Sarcasm detector ready.')


def detect_sarcasm(text):
    """
    Uses a pretrained RoBERTa model trained on Twitter irony data.
    Returns (is_sarcastic, flipped_emotion) or (False, None)
    """
    try:
        result = sarcasm_detector(text)[0]
        # Labels: 'irony' or 'non_irony'
        is_sarcastic = result['label'] == 'irony' and result['score'] > 0.85

        if is_sarcastic:
            # Determine what the REAL emotion likely is
            scores = vader.polarity_scores(text)
            if scores['neg'] > 0.2:
                return True, 'ANGER'
            return True, 'DISGUST'

    except Exception as e:
        print(f'  [sarcasm] failed: {e}')

    return False, None

# basically usees RoBERTa = proper transformer model trained on Twitter irony

# Test
if __name__ == '__main__':
    tests = [
        "oh great another Monday",
        "yeah sure totally fine",
        "wow thanks so much for nothing",
        "i am genuinely so happy today",
        "i love how nobody ever listens",
        "i feel so sad today",
    ]
    for t in tests:
        is_sarcastic, emotion = detect_sarcasm(t)
        print(f'{"SARCASTIC" if is_sarcastic else "genuine":>10} [{emotion or "—":>8}]  {t}')