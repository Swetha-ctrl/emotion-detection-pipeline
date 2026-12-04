from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from emotion_data import load_csv
from classifier_st import STClassifier

data = load_csv('emotions_balanced.csv')
texts = [t for t, l in data]
labels = [l for t, l in data]

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.2, stratify=labels, random_state=42
)

model = STClassifier()
model.train(list(zip(train_texts, train_labels)))

preds = [model.predict(t)[0] for t in test_texts]

print("Test sentences:", len(test_texts))
print("Accuracy:", accuracy_score(test_labels, preds))
print("Macro F1:", f1_score(test_labels, preds, average="macro"))
print(classification_report(test_labels, preds))