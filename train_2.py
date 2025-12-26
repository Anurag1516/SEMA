import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, MaxPooling1D,
    Bidirectional, LSTM, Dense, Dropout, Concatenate
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

# ================== CONFIG ==================
X_FILE = "1000_calls.txt"
Y_FILE = "labels.csv"

SEQ_LEN = 1000
VOCAB_SIZE = 350
API_EMBED_DIM = 128
SEM_EMBED_DIM = 16

BATCH_SIZE = 32
EPOCHS = 40

MODEL_OUT = "malware_family_semantic.keras"
ENCODER_OUT = "label_encoder_semantic.pkl"

# ================== SEMANTIC MAP ==================
API_SEMANTIC_GROUP = {
    179: "PROCESS", 180: "INJECTION", 181: "PROCESS",
    187: "INJECTION", 190: "INJECTION",
    192: "MEMORY", 195: "MEMORY", 203: "MEMORY", 207: "MEMORY",

    122: "NETWORK", 151: "NETWORK", 154: "NETWORK",
    168: "NETWORK", 162: "NETWORK", 175: "NETWORK",

    221: "REGISTRY", 222: "REGISTRY",
    232: "REGISTRY", 239: "REGISTRY",

    265: "SERVICE", 266: "SERVICE", 275: "SERVICE",

    287: "EVASION", 323: "EVASION", 28: "EVASION",

    291: "LOADER", 292: "LOADER", 293: "LOADER",
}

SEMANTIC_TO_ID = {
    "OTHER": 0,
    "PROCESS": 1,
    "INJECTION": 2,
    "MEMORY": 3,
    "NETWORK": 4,
    "REGISTRY": 5,
    "SERVICE": 6,
    "EVASION": 7,
    "LOADER": 8,
}

# ================== LOAD DATA ==================
print("[*] Loading labels...")
df_y = pd.read_csv(Y_FILE, header=None, names=["label"])

encoder = LabelEncoder()
y = encoder.fit_transform(df_y["label"])
joblib.dump(encoder, ENCODER_OUT)

num_classes = len(encoder.classes_)
print("[*] Classes:", encoder.classes_)

api_sequences = []
semantic_sequences = []

print("[*] Loading API sequences...")
with open(X_FILE, "r") as f:
    for line in f:
        line = line.replace(",", " ").strip()
        try:
            api_seq = [int(x) for x in line.split()]
        except:
            api_seq = [0]

        sem_seq = [
            SEMANTIC_TO_ID.get(
                API_SEMANTIC_GROUP.get(api, "OTHER"),
                0
            )
            for api in api_seq
        ]

        api_sequences.append(api_seq)
        semantic_sequences.append(sem_seq)

# ================== PAD ==================
X_api = pad_sequences(api_sequences, maxlen=SEQ_LEN, padding="post", truncating="post")
X_sem = pad_sequences(semantic_sequences, maxlen=SEQ_LEN, padding="post", truncating="post")

# ================== SPLIT ==================
X_api_tr, X_api_te, X_sem_tr, X_sem_te, y_tr, y_te = train_test_split(
    X_api, X_sem, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ================== MODEL ==================
print("[*] Building semantic-aware model...")

api_input = Input(shape=(SEQ_LEN,), name="api_input")
sem_input = Input(shape=(SEQ_LEN,), name="semantic_input")

api_emb = Embedding(VOCAB_SIZE, API_EMBED_DIM, name="api_embedding")(api_input)
sem_emb = Embedding(len(SEMANTIC_TO_ID), SEM_EMBED_DIM, name="semantic_embedding")(sem_input)

x = Concatenate(name="concat")([api_emb, sem_emb])

x = Conv1D(128, 5, activation="relu")(x)
x = MaxPooling1D(4)(x)
x = Bidirectional(LSTM(128, dropout=0.2))(x)

x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(
    inputs=[api_input, sem_input],
    outputs=output
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ================== TRAIN ==================
callbacks = [
    EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)
]

print("[*] Training started...")
model.fit(
    [X_api_tr, X_sem_tr],
    y_tr,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ================== EVALUATE ==================
print("[*] Evaluating...")
y_pred = np.argmax(model.predict([X_api_te, X_sem_te]), axis=1)

print(classification_report(y_te, y_pred, target_names=encoder.classes_))

# ================== SAVE ==================
model.save(MODEL_OUT)
print(f"[+] Model saved as {MODEL_OUT}")
