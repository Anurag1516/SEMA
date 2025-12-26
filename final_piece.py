import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib
from api_index import API_INDEX
from api_semantic_map import API_SEMANTIC_GROUP, SEMANTIC_TO_ID


# ================= LOAD ARTIFACTS =================
MODEL_PATH = "malware_family_semantic.keras"
ENCODER_PATH = "label_encoder_semantic.pkl"

T2_MODEL = tf.keras.models.load_model(MODEL_PATH)
T2_ENCODER = joblib.load(ENCODER_PATH)

SEQ_LEN = 1000

# ================= OPEN-SET CONFIG =================
CONFIDENCE_FLOOR = 0.40

# ================= SEMANTIC MAP =================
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

# ================= HELPERS =================
def build_semantic_sequence(api_seq):
    return [
        SEMANTIC_TO_ID.get(
            API_SEMANTIC_GROUP.get(api, "OTHER"), 0
        )
        for api in api_seq
    ]

def classify_threat(api_sequence):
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

def explain_prediction(api_sequence):
    """
    Semantic explainability using embedding-gradient saliency.
    Uses:
    - api_index.py        (API_INDEX)
    - api_semantic_map.py (API_SEMANTIC_GROUP, SEMANTIC_TO_ID)
    """

    api_seq = pad_sequences(
        [api_sequence],
        maxlen=SEQ_LEN,
        padding="post",
        truncating="post"
    )

    sem_seq = pad_sequences(
        [[
            SEMANTIC_TO_ID.get(
                API_SEMANTIC_GROUP.get(api, "OTHER"),
                0
            )
            for api in api_sequence
        ]],
        maxlen=SEQ_LEN,
        padding="post",
        truncating="post"
    )

    # Get embedding layers
    api_embedding = T2_MODEL.get_layer("api_embedding")
    sem_embedding = T2_MODEL.get_layer("semantic_embedding")

    with tf.GradientTape() as tape:
        api_emb = api_embedding(api_seq)
        sem_emb = sem_embedding(sem_seq)

        tape.watch(api_emb)

        x = tf.concat([api_emb, sem_emb], axis=-1)

        # Pass through remaining layers
        for layer in T2_MODEL.layers:
            if layer.name in ["api_embedding", "semantic_embedding", "concat"]:
                continue
            if layer.name == "api_input" or layer.name == "semantic_input":
                continue
            x = layer(x)

        class_idx = tf.argmax(x[0])
        score = x[0][class_idx]

    grads = tape.gradient(score, api_emb)[0]
    importance = tf.reduce_sum(tf.abs(grads), axis=1).numpy()

    top_positions = np.argsort(importance)[-8:][::-1]

    explained_apis = []
    explained_intents = set()

    for pos in top_positions:
        if pos < len(api_sequence):
            api_id = api_sequence[pos]

            # API name
            if api_id in API_INDEX:
                explained_apis.append(API_INDEX[api_id])

            # Semantic intent
            explained_intents.add(
                API_SEMANTIC_GROUP.get(api_id, "OTHER")
            )

    return explained_apis, list(explained_intents)


# ================= MAIN =================
def main():
    print("=" * 60)
    print(" AI-ASSISTED MALWARE BEHAVIOR CLASSIFIER (SEMANTIC)")
    print("=" * 60)

    with open("1000_calls.txt", "r") as f:
        lines = f.readlines()

    sample = random.choice(lines)
    api_sequence = [int(x) for x in sample.replace(",", " ").split()]

    family, confidence = classify_threat(api_sequence)

    print("\nTHREAT DETECTED")
    print(f"Classification : {family}")
    print(f"Confidence     : {confidence:.2%}")

    if not family.startswith("UNKNOWN"):
        apis, intents = explain_prediction(api_sequence)

        print("\nTop Contributing API Calls:")
        for api in apis:
            print(f" - {api}")
        print("\nBehavioral Intent Summary:")
        for intent in intents:
            print(f" - {intent}")
    else:
        print("\n[Explainability] Skipped (classification is UNKNOWN)")
    if family.startswith("UNKNOWN"):
        print("[Insight] Low confidence — possible novel malware family.")

if __name__ == "__main__":
    main()
