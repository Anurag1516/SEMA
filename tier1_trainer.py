import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# --- CONFIG ---
# This is the CSV you described earlier with columns 'Label', 'EventID_1.0', etc.
LMD_RAW_FILE = 'lmd_2023_raw.csv'
SAVE_MODEL_PATH = 'malware_binary_rf_v2.pkl'
SAVE_SCALER_PATH = 'malware_binary_scaler_v2.pkl'

def build_universal_features(df):
    """
    Groups the one-hot encoded EventIDs into the 7 Universal Buckets.
    Matches the schema of your T2 LSTM.
    """
    print("[*] Transforming OHE EventIDs into Universal Behavioral Buckets...")

    # Define mapping based on Sysmon Event IDs
    mapping = {
        'process_ops':   ['EventID_1.0', 'EventID_5.0'],
        'file_ops':      ['EventID_11.0', 'EventID_23.0', 'EventID_26.0'],
        'registry_ops':  ['EventID_12.0', 'EventID_13.0', 'EventID_14.0'],
        'network_ops':   ['EventID_3.0'],
        'dll_loading':   ['EventID_7.0'],
        'mem_injection': ['EventID_8.0'],
        'evasion':       ['EventID_2.0']
    }

    harmonized = pd.DataFrame(index=df.index)
    for bucket, cols in mapping.items():
        # Only sum columns that actually exist in the CSV
        valid_cols = [c for c in cols if c in df.columns]
        if valid_cols:
            harmonized[bucket] = df[valid_cols].sum(axis=1)
        else:
            harmonized[bucket] = 0

    return harmonized

def main():
    print("="*50)
    print("   RECOVERY: TRAINING BINARY BEHAVIORAL RF")
    print("="*50)

    # 1. Load LMD
    try:
        df = pd.read_csv(LMD_RAW_FILE)
        print(f"[*] Loaded {len(df)} LMD events.")
    except FileNotFoundError:
        print(f"[!] Error: {LMD_RAW_FILE} not found. Ensure the file is in this folder.")
        return

    # 2. Extract Features & Label
    X_universal = build_universal_features(df)
    y = df['Label'] # 1=Malware, 0=Benign

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_universal, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Robust Scaling (Critical for cross-dataset compatibility)
    print("[*] Scaling with RobustScaler (outlier protection)...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Train
    print("[*] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X_train_scaled, y_train)

    # 6. Evaluate
    y_pred = rf.predict(X_test_scaled)
    print("\n--- PERFORMANCE REPORT ---")
    print(classification_report(y_test, y_pred))
    print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4%}")

    # 7. Save
    joblib.dump(rf, SAVE_MODEL_PATH)
    joblib.dump(scaler, SAVE_SCALER_PATH)
    print(f"\n[*] Artifacts saved: {SAVE_MODEL_PATH}, {SAVE_SCALER_PATH}")

if __name__ == "__main__":
    main()
