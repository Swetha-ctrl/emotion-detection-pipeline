import sys
sys.path.append('../shared')

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS # Cross-Origin Resource Sharing 
from classifier_st import STClassifier
from emotion_data import load_csv
from agent_eng import (
    detect_emoji_emotion,
    detect_punctuation_signals,
    detect_word_choice,
    detect_length_signals,
    EMOTION_EMOJI,
)
from sarcasm import detect_sarcasm
from batch_processor import analyse_text, generate_explanation

app  = Flask(__name__)
CORS(app)

# Load model once on startup
print('Loading model...')
train_data = load_csv('emotions_balanced.csv')
model      = STClassifier()
model.train(train_data)
print('Ready!\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyse', methods=['POST'])
def analyse():
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'no text provided'}), 400

    emotion, confidence, method = analyse_text(text, model)
    explanation = generate_explanation(text, emotion, method)
    emoji       = EMOTION_EMOJI.get(emotion, '')

    return jsonify({
        'text':        text,
        'emotion':     emotion,
        'emoji':       emoji,
        'confidence':  round(confidence, 1),
        'method':      method,
        'explanation': explanation,
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)