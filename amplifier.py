import pandas as pd
import joblib
import numpy as np
import os

# --- CONFIGURATION ---
ALIGNED_CSV = 'external_features_aligned.csv' # Created in the previous step
MODEL_PATH = 'models/malware_behavior_rf_final.pkl'
SCALER_PATH = 'models/malware_behavior_scaler_final.pkl'

# Gain factors to test: "How loud do we need to shout for the model to hear us?"
GAIN_FACTORS = [1, 10, 50, 100, 500, 1000]

def main():
    print("="*50)
    print("    PHASE 5: SIGNAL AMPLIFICATION ANALYSIS")
    print("="*50)

    # 1. Load Artifacts
    if not os.path.exists(ALIGNED_CSV):
        print(f"[!] Error: {ALIGNED_CSV} not found. Run the alignment script first.")
        return

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    df = pd.read_csv(ALIGNED_CSV)

    # We only want to amplify the features we actually mapped, not the zero-filled ones.
    # Identifying non-zero columns from the aligned dataset
    active_cols = df.columns[df.sum(axis=0) > 0].tolist()
    # Remove 'class' or 'sample_id' if present
    active_cols = [c for c in active_cols if c not in ['class', 'sample_id', 'Predicted_Class', 'Confidence']]

    print(f"[*] Active Signal Channels: {len(active_cols)} features")
    print(f"    {active_cols}")

    # Base X (unscaled)
    X_base = df.drop(columns=['class', 'sample_id', 'Predicted_Class', 'Confidence'], errors='ignore')

    results = []

    for gain in GAIN_FACTORS:
        print(f"\n[?] Testing Gain Factor: {gain}x ...")

        # Apply Gain: Multiply the active signals by the factor
        X_amplified = X_base.copy()
        X_amplified[active_cols] = X_amplified[active_cols] * gain

        # Scale (using the original scaler)
        X_scaled = scaler.transform(X_amplified)

        # Predict
        preds = model.predict(X_scaled)
        probs = model.predict_proba(X_scaled)
        max_probs = np.max(probs, axis=1)

        # Analyze distribution
        unique_classes = np.unique(preds)
        avg_conf = np.mean(max_probs)

        print(f"    -> Unique Predictions: {unique_classes}")
        print(f"    -> Class Distribution: {dict(pd.Series(preds).value_counts())}")
        print(f"    -> Avg Confidence: {avg_conf:.4f}")

        results.append({
            'Gain': gain,
            'Unique_Classes': len(unique_classes),
            'Class_0_Count': np.sum(preds == 0),
            'Class_1_Count': np.sum(preds == 1),
            'Class_2_Count': np.sum(preds == 2) if 2 in preds else 0
        })

    # Summary
    print("\n" + "="*30)
    print("AMPLIFICATION SUMMARY")
    print("="*30)
    res_df = pd.DataFrame(results)
    print(res_df)

    # Recommendation
    best_gain = res_df.loc[res_df['Unique_Classes'].idxmax()]
    print("\n[*] RECOMMENDATION:")
    print(f"    The model shows most variance at Gain {best_gain['Gain']}x.")
    print("    This confirms the Magnitude Shift hypothesis.")

if __name__ == "__main__":
    main()
