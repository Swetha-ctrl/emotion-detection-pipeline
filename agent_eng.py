import sys
sys.path.append('../shared')

from classifier_st import STClassifier
from emotion_data import load_csv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from quote_scraper import get_quote 
from sarcasm import detect_sarcasm

EMOTION_EMOJI = {
    # JOY
    '😊': 'JOY', '😄': 'JOY', '😁': 'JOY', '🥰': 'JOY',
    '😆': 'JOY', '🤩': 'JOY', '😍': 'JOY', '🎉': 'JOY',
    # SADNESS
    '😢': 'SADNESS', '😭': 'SADNESS', '😔': 'SADNESS',
    '😞': 'SADNESS', '💔': 'SADNESS', '😿': 'SADNESS',
    # ANGER
    '😡': 'ANGER', '🤬': 'ANGER', '😤': 'ANGER',
    '👊': 'ANGER', '🖕': 'ANGER',
    # FEAR
    '😰': 'FEAR', '😨': 'FEAR', '😱': 'FEAR',
    '🙀': 'FEAR', '😳': 'FEAR',
    # LOVE
    '❤️': 'LOVE', '🥺': 'LOVE', '😘': 'LOVE',
    '💕': 'LOVE', '💗': 'LOVE', '🫶': 'LOVE',
    # SURPRISE
    '😲': 'SURPRISE', '🤯': 'SURPRISE', '😮': 'SURPRISE',
    '🫢': 'SURPRISE', '👀': 'SURPRISE',
    # DISGUST
    '🤢': 'DISGUST', '🤮': 'DISGUST', '😷': 'DISGUST',
    # SHAME
    '🙈': 'SHAME', '😳': 'SHAME', '🫣': 'SHAME',
    # GUILT
    '😬': 'GUILT', '🫠': 'GUILT',
}

def detect_emoji_emotion(text):
    """Returns emotion if a strong emoji is found, else None."""
    for emoji, emotion in EMOTION_EMOJI.items():
        if emoji in text:
            return emotion
    return None

def detect_punctuation_signals(text):
        """Analyses punctuation and capitalisation as emotion signals. 
        Returrns a dict of signals."""

        exclamations = text.count('!')
        questions = text.count('?')
        ellipsis = text.count('...')
        caps_words = sum(1 for w in text.split() if w.isupper() and len(w)>1)
        caps_ratio   = sum(1 for c in text if c.isupper()) / max(len(text), 1)

        if caps_words >= 2 or caps_ratio > 0.5: 
            return 'ANGER'      # SCREAMING IN CAPS = anger
        
        if exclamations >= 3:
            return 'ANGER'      # Too many !!! = frustration
        
        if ellipsis >= 1:
            return 'SADNESS'    # trailing off... = sadness
        
        if questions >= 2:
            return 'FEAR'       # multiple ?? = anxiety/confusion

        return None             # no strong signal

vader = SentimentIntensityAnalyzer()
def detect_word_choice(text): 
    """
    Uses VADER to analyse sentiment and word choice.
    VADER knows 7,500+ words and their emotional weights —
    no manual listing needed."""
    
    scores = vader.polarity_scores(text)

    #scores returns: {'neg': 0.0, 'nev':0.5, 'pos':0.5,'compound': 0.8}

    # compound = -1 (most negative) to +1 (most positive)

    compound = scores['compound']
    neg = scores['neg']
    pos = scores['pos']

    if compound <= -0.6:
        # high negativity with question = FEAR
        if text.count('?') >= 1: 
            return 'FEAR'
        return 'SADNESS'
    
    #moderate negative --> could be ANGER
    if compound <= -0.3 and neg > 0.5: 
        return 'ANGER'
    
    # strong pos --> JOY
    if compound >= 0.6: 
        return 'JOY'
    
    return None # nuetral - let classifier decide

def detect_length_signals(text): 
    """Analyses sentence length as an emotion signal.
    Very short = dismissive or overwhelmed
    Very long = venting = SADNESS or ANGER"""

    words     = text.split()
    word_count = len(words)
    text_lower = text.lower().strip('! ')

    # Greetings — no emotion
    GREETINGS = {'hi', 'hey', 'hello', 'hii', 'hiii', 'hiiii',
                 'hihihi', 'hihihihi', 'heyyy', 'heyy', 'sup', 'yo'}
    if text_lower in GREETINGS or all(c in 'hi! ' for c in text_lower):
        return None
    
    scores = vader.polarity_scores(text)

    if word_count <= 3:
        if scores['compound'] <= -0.2:
            return 'SADNESS'
    # Very short (1-3 words) + negative/neutral sentiment = dismissive sadness
    # e.g. "fine", "ok", "whatever", "nothing"
    if word_count <= 3:
        if scores['compound'] <= 0.3:   # not clearly positive
            return 'SADNESS'

    # Very long (30+ words) = venting
    if word_count >= 20:
        if scores['compound'] <= -0.2:
            return 'SADNESS'    # long + negative = venting sadness
        if scores['neg'] > 0.3:
            return 'ANGER'      # long + aggressive = venting anger
        # Extra check — long sentence with low positivity = venting
    if scores['compound'] <= 0.5 and word_count >= 25:
        return 'SADNESS'
    return None

def detect_physical_expression(text):
    """
    Detects physical emotion expressions using POS tagging + VADER.
    No manual word lists — learns from sentence structure + sentiment.
    """
    import nltk
    scores   = vader.polarity_scores(text)
    compound = scores['compound']
    neg      = scores['neg']
    pos      = scores['pos']

    try:
        tokens = nltk.word_tokenize(text.lower())
        tagged = nltk.pos_tag(tokens)

        # Past tense verbs = physical action
        past_verbs = [w for w, t in tagged if t == 'VBD']
        # Present tense verbs = ongoing physical state
        present_verbs = [w for w, t in tagged if t in ('VBZ', 'VBP', 'VBG')]

        has_action = len(past_verbs) > 0
        has_state  = len(present_verbs) > 0

        # Physical action + strong negative = ANGER
        if has_action and compound <= -0.2:
            return 'ANGER'

        # Physical state + strong negative = FEAR or SADNESS
        if has_state and compound <= -0.4:
            if neg > 0.3:
                return 'FEAR'
            return 'SADNESS'

        # Physical state + positive = JOY
        if has_state and compound >= 0.4:
            return 'JOY'

    except Exception:
        pass

    return None
class FriendAgent: 
    """
    
    A conversational agent that detects your emotion and responds like a caring friend. 

    Architecture: 
    - perceive(): read and understand input
    - think(): decide how to respond
    - act(): generate and deliver response
    - run(): the main loop tying it all together
    """

    def __init__(self,train_path='emotions_balanced.csv'): 
        self.memory = []
        self.current_emotion = None
        self.previous_emotion = None
        self.turn_count = 0 # tracks how many messages have been exchanges so that agent knows it is the first msg

        print('Loading model...')
        train_data = load_csv(train_path)
        self.model = STClassifier()
        self.model.train(train_data) 
        print('Ready.\n')

    def perceive(self,user_text): 
        """
        Turns raw text into structured understanding. 
        Returns a 'perception' dict the agent can reason about.
        """
        # 0. Sarcasm check — runs first
        is_sarcastic, flipped_emotion = detect_sarcasm(user_text)
        if is_sarcastic:
            return {
                'text':        user_text,
                'emotion':     flipped_emotion,
                'confidence':  90.0,
                'is_followup': self.turn_count > 0,
            }
    
        emoji_emotion = detect_emoji_emotion(user_text)
        if emoji_emotion:
            return {
                'text': user_text,
                'emotion': emoji_emotion,
                'confidence': 99.0,
                'is_followup': self.turn_count > 0,
            }
        
        # 2. Check punctuation signals
        punct_emotion = detect_punctuation_signals(user_text)
        if punct_emotion:
            return {
                'text':        user_text,
                'emotion':     punct_emotion,
                'confidence':  85.0,
                'is_followup': self.turn_count > 0,
            }

        # word choice analysis
        word_emotion = detect_word_choice(user_text)
        if word_emotion: 
            return {
                'text':        user_text,
                'emotion':     word_emotion,
                'confidence':  80.0,
                'is_followup': self.turn_count > 0,
            }
        # 4. Sentence length signals   ← ADD THIS BLOCK
        length_emotion = detect_length_signals(user_text)
        if length_emotion:
            return {
                'text':        user_text,
                'emotion':     length_emotion,
                'confidence':  75.0,
                'is_followup': self.turn_count > 0,
            }
        
        # 4.5 Physical expression detection
        physical_emotion = detect_physical_expression(user_text)
        if physical_emotion:
            return {
                'text':        user_text,
                'emotion':     physical_emotion,
                'confidence':  78.0,
                'is_followup': self.turn_count > 0,
            }

        # 5. Classifier
        emotion, confidence, _ = self.model.predict_with_confidence(user_text)

        if confidence < 20: 
            emotion = None

        return {
            'text': user_text,
            'emotion': emotion,
            'confidence':confidence,
            'is_followup': self.turn_count > 0,
        }
    
    def think(self,perception): 
        '''
        Given what the agent perceived, decide on a response strategy. Returns a decision dict
        '''

        decision = {
            'emotion': perception['emotion'],
            'strategy': 'comfort', # default to be supportive
            'confidence': perception['confidence'], 
            'ask_followup':False,
            'user_text':perception['text']
        }
        return decision 
    
    def act(self,decision):
        emotion   = decision['emotion']
        user_text = decision['user_text']

        if emotion is None:
            return "No strong emotion detected."

        emoji = EMOTION_EMOJI.get(emotion, '')
        quote = get_quote(emotion, user_text)

        if quote:
            return (
                f"{emoji} {emotion}\n\n"
                f'"{quote["text"]}"\n'
                f'— {quote["author"]}'
            )
        return f"{emoji} {emotion}"

    def remember(self,user_text,perception,response): 
        'Save this turn to memory.'
        self.memory.append({
            'turn': self.turn_count,
            'text': user_text,
            'emotion': perception['emotion'],
            'response':response,
        })
        self.previous_emotion = self.current_emotion
        self.current_emotion = perception['emotion']
        self.turn_count += 1

    def run(self): 
        print('-'*48)
        print('Hey I am here. Tell me how you are feeling.')
        print(" (type 'quit' to exit)")
        print('-'*48 + '\n')

        while True: 
            try: 
                user_text = input('You: ').strip()
            except: 
                print('\nFriend: Take care!')
                break
            
            if not user_text: 
                continue

            if user_text.lower() in ('quit','exit','bye','leaving','thanks'): 
                print('Friend: Take care of yourself. I am always here.')
                break

            perception = self.perceive(user_text)
            decision = self.think(perception)
            response = self.act(decision)

            print(f"Friend: {response} \n" )

            self.remember(user_text,perception,response)

    

if __name__ == '__main__':
    agent = FriendAgent()
    agent.run()
    