import pandas as pd
import joblib
import numpy as np
import os

# --- CONFIGURATION ---
INPUT_CSV = 'external_api_behavior_features.csv'
ALIGNED_CSV = 'external_features_aligned.csv'
MODEL_PATH = 'models/malware_behavior_rf_final.pkl'
SCALER_PATH = 'models/malware_behavior_scaler_final.pkl'

# --- UPDATED MAPPING (CRITICAL FIXES) ---
MAPPING = {
    'process_ops':   'EventID_1.0',   # Process Creation
    'file_ops':      'EventID_11.0',  # File Creation
    'registry_ops':  'EventID_13.0',  # Registry Value Set
    'network_ops':   'EventID_3.0',   # Network Connection (FIXED: was 'net_ops')
    'dll_loading':   'EventID_7.0',   # Image Loaded
    'mem_injection': 'EventID_8.0',   # CreateRemoteThread
    'evasion':       'EventID_2.0',   # Process Changed File Creation Time (Timestomping)
}

def main():
    print("="*50)
    print("    PHASE 4: FINAL ALIGNMENT & VALIDATION")
    print("="*50)

    # 1. Load Artifacts
    print(f"[*] Loading model artifacts...")
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print(f"[!] CRITICAL: Artifacts not found.")
        return
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Get expected features from scaler
    if hasattr(scaler, 'feature_names_in_'):
        expected_features = scaler.feature_names_in_
    else:
        print("[!] Scaler missing feature names. Cannot align.")
        return

    # 2. Load and Align Data
    print(f"[*] Loading external data: {INPUT_CSV}")
    df_external = pd.read_csv(INPUT_CSV)

    # Create aligned dataframe
    df_aligned = pd.DataFrame(0, index=df_external.index, columns=expected_features)

    mapped_count = 0
    print("[*] Performing Semantic Mapping...")
    for csv_col, model_col in MAPPING.items():
        if csv_col in df_external.columns and model_col in expected_features:
            df_aligned[model_col] = df_external[csv_col]
            mapped_count += 1
            print(f"    [+] {csv_col} -> {model_col}")
        elif csv_col in df_external.columns:
             print(f"    [!] Warning: {csv_col} exists but model has no slot for {model_col}")

    print(f"[*] Mapping complete. {mapped_count} signals captured.")

    # 3. Inference
    print("[*] Scaling data...")
    X_scaled = scaler.transform(df_aligned)

    print("[*] Running Random Forest Inference...")
    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)

    # 4. Results Analysis
    results = pd.DataFrame({
        'Sample_ID': df_external.get('sample_id', df_external.index),
        'Predicted_Class': y_pred,
        'Confidence': np.max(y_prob, axis=1)
    })

    print("\n" + "-"*30)
    print("INFERENCE RESULTS SUMMARY")
    print("-"*30)
    print(results['Predicted_Class'].value_counts())
    print("-"*30)

    # Check if we broke the 'All Zeros' curse
    unique_preds = results['Predicted_Class'].nunique()
    if unique_preds > 1:
        print("[*] SUCCESS: Model is distinguishing between classes!")
    else:
        print("[!] NOTICE: Model is still predicting a single class. This might indicate strong domain shift or weak signal.")

    results.to_csv('final_validation_results.csv', index=False)
    print(f"\n[*] detailed results saved to 'final_validation_results.csv'")

if __name__ == "__main__":
    main()
