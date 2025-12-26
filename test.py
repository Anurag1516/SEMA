import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib

from api_semantic_map import API_SEMANTIC_GROUP, SEMANTIC_TO_ID

# ================= CONFIG =================
SEQ_LEN = 1000
CONFIDENCE_FLOOR = 0.40

# ================= LOAD ARTIFACTS =================
T2_MODEL = tf.keras.models.load_model("malware_family_semantic.keras")
T2_ENCODER = joblib.load("label_encoder_semantic.pkl")

# ================= HELPERS =================
def build_semantic_sequence(api_seq):
    return [
        SEMANTIC_TO_ID.get(
            API_SEMANTIC_GROUP.get(api, "OTHER"),
            0
        )
        for api in api_seq
    ]

def predict(api_sequence):
    api_seq = pad_sequences(
        [api_sequence],
        maxlen=SEQ_LEN,
        padding="post",
        truncating="post"
    )

    sem_seq = pad_sequences(
        [build_semantic_sequence(api_sequence)],
        maxlen=SEQ_LEN,
        padding="post",
        truncating="post"
    )

    probs = T2_MODEL.predict([api_seq, sem_seq], verbose=0)
    idx = np.argmax(probs[0])
    confidence = probs[0][idx]

    if confidence < CONFIDENCE_FLOOR:
        return "UNKNOWN / NOVEL MALWARE", confidence

    return T2_ENCODER.classes_[idx], confidence

# ================= MAIN TEST =================
def main():
    print("=" * 60)
    print("   ADVERSARIAL STRESS TEST (SEMANTIC MODEL)")
    print("=" * 60)

    with open("1000_calls.txt", "r") as f:
        lines = f.readlines()

    # -------- BASELINE SAMPLE --------
    base_seq = [int(x) for x in random.choice(lines).replace(",", " ").split()]
    base_family, base_conf = predict(base_seq)

    print(f"\n[*] BASELINE:")
    print(f"    {base_family} ({base_conf:.2%})")

    # -------- ATTACK 1: BENIGN PADDING --------
    padding = [12] * 200
    padded_seq = padding + base_seq

    fam, conf = predict(padded_seq)
    print(f"\n[!] ATTACK 1 — Padding:")
    print(f"    {fam} ({conf:.2%})")

    # -------- ATTACK 2: SEQUENCE DILUTION --------
    diluted_seq = []
    for x in base_seq:
        diluted_seq.append(x)
        diluted_seq.append(random.randint(90, 150))

    fam, conf = predict(diluted_seq)
    print(f"\n[!] ATTACK 2 — Dilution:")
    print(f"    {fam} ({conf:.2%})")

    # -------- ATTACK 3: EARLY EXIT --------
    truncated_seq = base_seq[:100]

    fam, conf = predict(truncated_seq)
    print(f"\n[!] ATTACK 3 — Truncation:")
    print(f"    {fam} ({conf:.2%})")

    print("\n[✔] Stress test completed.")

if __name__ == "__main__":
    main()
