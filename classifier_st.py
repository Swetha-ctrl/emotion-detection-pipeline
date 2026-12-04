from sentence_transformers import SentenceTransformer
import numpy as np

# Emotions that tend to dominate — apply slight penalty
DOMINANT_PENALTY = {'FEAR': 0.05,}

class STClassifier: 
    """
    Emotion classifier using Sentence Transformers. 
    Understands meaning, not just word counts.
    """

    def __init__(self): 
        print('Loading sentence transformer model...')
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = {}
        self.labels = []

        print('Model loaded.')

    def train(self,training_data): 
        """
        Encode every training sentence into a 384-dim vector. 
        Group vectors by emotion label
        """

        print(f'Encoding {len(training_data):,} sentences...')

        label_sentences = {}
        for text,label in training_data: 
            if label not in label_sentences: 
                label_sentences[label] = []

            label_sentences[label].append(text)

        self.labels = list(label_sentences.keys())

        for label,sentences in label_sentences.items(): 
            vecs = self.model.encode(sentences,show_progress_bar=False)
            self.embeddings[label] = np.mean(vecs, axis=0)
            print(f'{label}: {len(sentences)} sentences encoded.')

        print(f'Training complete. {len(self.labels)} emotions.')

    def predict(self, text):
        vec    = self.model.encode([text])[0]
        scores = {}

        for label, centroid in self.embeddings.items():
            similarity = np.dot(vec, centroid) / (
                np.linalg.norm(vec) * np.linalg.norm(centroid)
            )
            # Apply penalty to dominant emotions
            penalty = DOMINANT_PENALTY.get(label, 0)
            scores[label] = float(similarity) - penalty

        best_label = max(scores, key=scores.get)
        return best_label, scores
    def predict_with_confidence(self,text): 
        label,scores = self.predict(text)

        # shift scores to positive range then normalise to % 
        min_score = min(scores.values())
        shifted = {l:s - min_score for l,s in scores.items()}
        total = sum(shifted.values()) or 1
        probs = {l:v / total * 100 for l,v in shifted.items()}

        return label,round(probs[label],1), probs
    
if __name__ == '__main__': 
    from emotion_data import load_csv
    import sys
    sys.path.append('../shared')

    print('Loading data...')
    data = load_csv('emotions_balanced.csv')
    model = STClassifier()
    model.train(data)

    tests = [
        'my hands wont stop shaking',
        'i cant stop smiling today',
        'i feel so empty inside',
        'i slammed the door so hard',
        'i cant believe what just happened',
    ]

    for t in tests: 
        label,conf, _ = model.predict_with_confidence(t)
        print(f'\n{label} {conf}% {t}')