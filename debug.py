import joblib
import pandas as pd

# Load artifacts
scaler = joblib.load('models/malware_behavior_scaler_final.pkl')
df = pd.read_csv('external_api_behavior_features.csv')

# Get expected and actual features
expected = getattr(scaler, 'feature_names_in_', [])
if len(expected) == 0:
    # Fallback if scaler doesn't have names (unlikely with recent sklearn)
    print("⚠️ Scaler doesn't store feature names. Check your training script.")

actual = df.columns.tolist()

# Compare
print(f"Model expects {len(expected)} features.")
print(f"CSV provides {len(actual)} features.\n")

print("--- First 5 Expected Features (Model) ---")
print(expected[:5])
print("\n--- First 5 Actual Features (CSV) ---")
print(actual[:5])

# Find potential matches (fuzzy check)
print("\n--- Potential Naming Conflicts ---")
for exp in expected:
    for act in actual:
        if exp.lower() in act.lower() or act.lower() in exp.lower():
            if exp != act:
                print(f"Mismatch? Expected: '{exp}' | Found: '{act}'")
