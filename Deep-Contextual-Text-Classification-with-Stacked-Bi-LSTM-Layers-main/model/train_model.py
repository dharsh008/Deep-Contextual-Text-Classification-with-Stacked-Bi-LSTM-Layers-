import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout

# 1. EXPANDED TRAINING DATA
# Labels: 0: Sadness, 1: Joy, 2: Anger, 3: Love, 4: Fear, 5: Surprise
sentences = [
    # Joy
    "I feel so happy today!", "This is a wonderful experience.", "I am very joyful.",
    "The world is a beautiful place.", "I'm having a great time!", "This is fantastic.",
    "I'm so excited about this!", "Today is a sunny and happy day.",
    # Love
    "Love is everything.", "I feel cherished.", "I really like you.",
    "You are so kind and sweet.", "I feel a lot of affection.", "This is very romantic.",
    "I love spending time with you.", "My heart is full of love.",
    # Anger
    "This makes me so angry!", "I hate this situation.", "That is very frustrating.",
    "I am so annoyed right now.", "Stop doing that, it's irritating!", "I'm furious!",
    "I don't like how this is going.", "This is totally unfair and maddening.",
    # Sadness
    "I am feeling very sad.", "This is a lonely night.", "I feel depressed.",
    "Everything feels so grey and gloomy.", "I want to cry.", "I'm heartbroken.",
    "Feeling very down today.", "It's a very sad situation.",
    # Fear
    "I am scared of the dark.", "This is terrifying.", "I feel anxious.",
    "I'm worried about what might happen.", "I'm panicking!", "This is so spooky.",
    "I feel a sense of dread.", "I am frightened by this noise.",
    # Surprise
    "I am so surprised right now!", "That was unexpected!", "Wow, I didn't see that coming!",
    "What a shock!", "I can't believe it!", "This is so surprising!",
    "I am amazed by this!", "I was caught off guard!"
]
labels = [1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5]

# 2. PREPROCESSING
vocab_size = 1000
max_length = 20
trunc_type = 'post'
padding_type = 'post'
oov_tok = "<OOV>"

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(sentences)
word_index = tokenizer.word_index

sequences = tokenizer.texts_to_sequences(sentences)
padded = pad_sequences(sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

labels = np.array(labels)

# 3. BUILD THE STACKED BIDIRECTIONAL RNN MODEL
model = Sequential([
    Embedding(vocab_size, 16, input_length=max_length),
    
    # STACKED BIDIRECTIONAL LAYERS (The Practice Topic)
    # Layer 1: Returns sequences to feed into the next layer
    Bidirectional(LSTM(32, return_sequences=True)),
    Dropout(0.2),
    
    # Layer 2: Final bidirectional layer before classification
    Bidirectional(LSTM(16)),
    Dropout(0.2),
    
    # OUTPUT LAYERS
    Dense(24, activation='relu'),
    Dense(6, activation='softmax') # 6 Emotion Classes
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 4. TRAINING
print("\n--- Training the Stacked Bi-RNN ---")
model.fit(padded, labels, epochs=100, verbose=1, validation_split=0.1)

# 5. SAVE MODEL & TOKENIZER
# Get the absolute path to the 'model' directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, '../model')
os.makedirs(SAVE_DIR, exist_ok=True)

MODEL_FILE = os.path.join(SAVE_DIR, 'emotion_model.h5')
TOKEN_FILE = os.path.join(SAVE_DIR, 'tokenizer.json')

model.save(MODEL_FILE)
with open(TOKEN_FILE, 'w') as f:
    json.dump(tokenizer.to_json(), f)

print(f"\nModel and Tokenizer successfully saved to {SAVE_DIR}")
