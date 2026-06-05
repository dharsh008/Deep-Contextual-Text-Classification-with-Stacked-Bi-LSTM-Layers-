import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout

# ==========================================
# 1. DATA PREPARATION (Practice Samples)
# ==========================================
# Emotions: 0: Sadness, 1: Joy, 2: Anger, 3: Love, 4: Fear, 5: Surprise
sentences = [
    "I feel so happy today!", "This is a wonderful experience.", "I am very joyful.",
    "The world is a beautiful place.", "Love is everything.", "I feel cherished.",
    "This makes me so angry!", "I hate this situation.", "That is very frustrating.",
    "I am feeling very sad.", "This is a lonely night.", "I feel depressed.",
    "I am scared of the dark.", "This is terrifying.", "I feel anxious.",
    "I am so surprised right now!", "That was unexpected!", "Wow, I didn't see that coming!"
]
labels = [1, 1, 1, 1, 3, 3, 2, 2, 2, 0, 0, 0, 4, 4, 4, 5, 5, 5]

# Hyperparameters
vocab_size = 500
max_length = 20
trunc_type = 'post'
padding_type = 'post'
oov_tok = "<OOV>"

# Tokenize and Pad
tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(sentences)
sequences = tokenizer.texts_to_sequences(sentences)
padded = pad_sequences(sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)
labels = np.array(labels)

# ==========================================
# 2. THE STACKED BIDIRECTIONAL RNN MODEL
# ==========================================
# This is the core "Stacking" practice
model = Sequential([
    Embedding(vocab_size, 16, input_length=max_length),
    
    # LAYER 1: Bidirectional LSTM (Returns sequences for stacking)
    Bidirectional(LSTM(32, return_sequences=True)),
    Dropout(0.2),
    
    # LAYER 2: Stacked Bidirectional LSTM (Processes output of Layer 1)
    Bidirectional(LSTM(16)),
    Dropout(0.2),
    
    # Output Layers
    Dense(12, activation='relu'),
    Dense(6, activation='softmax') # 6 Emotion Categories
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print("\n--- Model Architecture ---")
model.summary()

# ==========================================
# 3. TRAINING
# ==========================================
print("\n--- Training the Stacked Bi-RNN ---")
model.fit(padded, labels, epochs=80, verbose=0) # Hidden training loop for clean output
print("✓ Training Completed Successfully!")

# ==========================================
# 4. PREDICTION FUNCTION
# ==========================================
EMOTION_MAP = {0: "Sadness", 1: "Joy", 2: "Anger", 3: "Love", 4: "Fear", 5: "Surprise"}

def predict_emotion(text):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=max_length, padding=padding_type, truncating=trunc_type)
    pred = model.predict(pad, verbose=0)
    idx = np.argmax(pred)
    conf = np.max(pred) * 100
    return EMOTION_MAP[idx], conf

# ==========================================
# 5. INTERACTIVE DEMO
# ==========================================
print("\n" + "="*40)
print("   EMOTOLINK: AI EMOTION DETECTOR    ")
print("="*40)
print("Type a sentence to test the Stacked Bi-RNN.")
print("(Type 'exit' to stop)\n")

while True:
    user_input = input("Enter your feeling: ")
    if user_input.lower() == 'exit':
        break
    
    emotion, confidence = predict_emotion(user_input)
    print(f">> Detected Emotion: {emotion.upper()} ({confidence:.1f}% Confidence)")
    print("-" * 20)
