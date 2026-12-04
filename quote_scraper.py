import re
import random
from ddgs import DDGS

EMOTION_QUERIES = {
    'SADNESS':  ['sadness quotes', 'feeling sad quotes', 'quotes about grief', 'loneliness quotes'],
    'JOY':      ['happiness quotes', 'joy quotes', 'feeling happy quotes', 'positive quotes'],
    'ANGER':    ['anger quotes', 'frustration quotes', 'quotes about rage'],
    'FEAR':     ['fear quotes', 'courage quotes', 'overcoming fear quotes'],
    'LOVE':     ['love quotes', 'friendship quotes', 'caring quotes'],
    'SURPRISE': ['surprise quotes', 'wonder quotes', 'unexpected quotes'],
    'DISGUST':  ['integrity quotes', 'truth quotes', 'morality quotes'],
    'SHAME':    ['shame quotes', 'humility quotes', 'growth quotes'],
    'GUILT':    ['guilt quotes', 'forgiveness quotes', 'regret quotes'],
}

def search_quotes(emotion, user_text):
    queries = EMOTION_QUERIES.get(emotion, ['life quotes'])
    query   = random.choice(queries)
    quotes  = []

    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=15)
            for r in results:
                body = r.get('body', '')

                # Pattern 1 — curly quotes
                matches = re.findall(r'[\u201c]([^\u201d]{20,200})[\u201d]', body)

                # Pattern 2 — straight quotes
                if not matches:
                    matches = re.findall(r'"([^"]{20,200})"', body)

                # Pattern 3 — grab sentences but filter out junk
                if not matches:
                    JUNK_WORDS = [
                        'quotes about', 'find quotes', 'read quotes',
                        'share quotes', 'discover', 'visiting', 'browse',
                        'collection', 'these quotes', 'goodreads',
                        'added by', 'not verified', 'hope these',
                        'click here', 'sign up', 'subscribe',
                        'apr ', 'jan ', 'feb ', 'mar ', 'may ', 'jun ',
                        'jul ', 'aug ', 'sep ', 'oct ', 'nov ', 'dec ',
                    ]
                    sentences = []
                    for s in body.split('.'):
                        s = s.strip()
                        if not (30 < len(s) < 200):
                            continue
                        if any(skip in s.lower() for skip in JUNK_WORDS):
                            continue
                        sentences.append(s)
                    if sentences:
                        matches = [sentences[0]]

                for match in matches:
                    author_match = re.search(
                        r'[―—–-]\s*([A-Z][a-zA-Z\s\.]{2,40})', body
                    )
                    author = author_match.group(1).strip() if author_match else 'Unknown'
                    quotes.append({
                        'text':   match.strip(),
                        'author': author,
                    })

    except Exception as e:
        print(f'  [scraper] search failed: {e}')

    return quotes
def pick_best_quote(quotes, user_text):
    if not quotes:
        return None

    user_words = set(user_text.lower().split())
    scored     = []

    for quote in quotes:
        quote_words  = set(quote['text'].lower().split())
        overlap      = len(user_words & quote_words)
        length_score = 1 / (len(quote['text'].split()) + 1)
        total_score  = overlap + length_score
        scored.append((total_score, quote))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_3 = [q for _, q in scored[:3]]
    return random.choice(top_3)


def get_quote(emotion, user_text):
    print(f'  [agent] searching web for {emotion} quotes...')
    quotes = search_quotes(emotion, user_text)
    if not quotes:
        return None
    return pick_best_quote(quotes, user_text)