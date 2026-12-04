import math 
from preprocessor import extract_all_features

class NaiveBayesClassifier: 
    def __init__(self): 
        self.word_counts = {}
        self.total_words = {}
        self.label_counts = {}
        self.vocabulary = set()
        self.total_sentences = 0 

    def train(self,training_data): 
        self.total_sentences = len(training_data)

        for text,label in training_data: 
            feats = extract_all_features(text)
            self.label_counts[label] = self.label_counts.get(label,0) + 1

            if label not in self.word_counts: 
                self.word_counts[label] = {}
                self.total_words[label] = 0

            for word in feats['words']: 
                self.vocabulary.add(word) 
                (self.word_counts[label][word])  = self.word_counts[label].get(word,0) + 1
                self.total_words[label] += 1

        print(f'Trained on {self.total_sentences:,} sentences')
        print(f"Vocabulary: {len(self.vocabulary):,} unique words")

    def predict(self,text): 
        feats = extract_all_features(text)
        vocab_size =len(self.vocabulary)

        best_label = None
        best_score = float('-inf')
        scores = {}

        for label in self.label_counts:  # prior probability
            p_label = self.label_counts[label]/self.total_sentences 
            score = math.log(p_label)

            for word in feats['words']: # word likelihood
                word_count = self.word_counts[label].get(word,0)
                p_word = (word_count + 1)/ (self.total_words[label] + vocab_size)
                score += math.log(p_word)

            scores[label] = score
            if score > best_score: 
                best_score  = score
                best_label = label

        return best_label, scores
        
    def predict_with_confidence(self,text): 
        label,scores = self.predict(text)

        min_score = min(scores.values())  # finds the lowest score
        shifted = {l:s - min_score for l,s in scores.items()} # subtracts from the minimum from every score 

        total = sum(shifted.values()) # adds all the shifted scores
        if total == 0: 
            total = 1 
        probs = {l:v / total * 100 for l,v in shifted.items()}

        return label,round(probs[label],1),probs

# Testing
# if __name__ == '__main__': 
#     from emotion_data import load_csv # importing the function
#     print('Loading Data...')
#     data = load_csv('training.csv')
#     model = NaiveBayesClassifier()
#     model.train(data)

#     tests = [
#         "I feel so hopeless and empty",
#         "I am so happy today",
#         "I cant stop worrying about everything",
#     ]

#     for t in tests: 
#         label,confidence, _ = model.predict_with_confidence(t)
#         print(f'\n[{label} {confidence}%] {t}')