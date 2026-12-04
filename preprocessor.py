
import string
import nltk # nltk stopwords
from collections import Counter 

nltk.download('stopwords')
from nltk.corpus import stopwords

NEGATION_WORDS = {
    # Direct negations
    'not', 'never', 'no', 'nothing', 'nobody', 'nowhere', 'neither', 'nor',
    # Contractions (written out)
    "can't", "won't", "don't", "doesn't", "didn't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "wouldn't",
    "couldn't", "shouldn't", "mightn't", "mustn't",
    # Contractions (without apostrophe — how your dataset is written)
    'cant', 'wont', 'dont', 'doesnt', 'didnt', 'isnt', 'arent',
    'wasnt', 'werent', 'havent', 'hasnt', 'hadnt', 'wouldnt',
    'couldnt', 'shouldnt',
    # Soft negations
    'barely', 'hardly', 'scarcely', 'seldom', 'rarely',
    # Limiting words that flip meaning
    'without', 'lack', 'lacking', 'fails', 'failed', 'unable',
}

STOP_WORDS = set(stopwords.words('english')) - NEGATION_WORDS

def preprocess(text): 
    text = text.lower()
    text = text.translate(str.maketrans('','',string.punctuation))
    words = text.split()
    words = [w for w in words if w not in STOP_WORDS and len(w)>1]
    return words 

def extract_all_features(raw_text):
    words = preprocess(raw_text)

    #negation detection
    negated_words = []
    negate = False
    for word in words: 
        if word in NEGATION_WORDS: 
            negate = True
        elif negate: 
            negated_words.append('NOT_' + word)
            negate = False

    all_words = words + negated_words
    counts = Counter(words)

    return {
        'words': all_words,
        'word_count': len(words),
        'has_negation': int(any(w in NEGATION_WORDS for w in words)),
        'repeated_words':sum(1 for c in counts.values() if c>1),

    }