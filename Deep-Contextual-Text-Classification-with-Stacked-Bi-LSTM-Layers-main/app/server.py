import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# CONFIGURATION - USE ABSOLUTE PATHS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '../model/emotion_model.h5')
TOKEN_PATH = os.path.join(BASE_DIR, '../model/tokenizer.json')

# MAPPING
EMOTION_MAP = {
    0: "Sadness", 1: "Joy", 2: "Anger", 3: "Love", 4: "Fear", 5: "Surprise"
}

# LOAD MODEL & TOKENIZER
if os.path.exists(MODEL_PATH) and os.path.exists(TOKEN_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKEN_PATH, 'r') as f:
        tokenizer_json = json.load(f)
        tokenizer = tokenizer_from_json(tokenizer_json)
else:
    model = None
    tokenizer = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not tokenizer:
        return jsonify({"error": "Model not loaded. Please train the model first."}), 500
    
    data = request.get_json()
    text = data.get('text', '')
    
    # Preprocess
    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequences, maxlen=20, padding='post', truncating='post')
    
    # Predict
    prediction = model.predict(padded)
    predicted_class = np.argmax(prediction[0])
    confidence = float(np.max(prediction[0]))
    
    return jsonify({
        "emotion": EMOTION_MAP[predicted_class],
        "confidence": confidence,
        "class": int(predicted_class)
    })

if __name__ == '__main__':
    print("\n--- Starting EmotoLink Server ---")
    app.run(debug=True, port=5000)
