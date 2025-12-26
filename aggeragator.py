import pandas as pd

# Load only required columns
file = r"LMD-2023 [1.75M Elements][Labelled+Preprocessed].csv"

df = pd.read_csv(file)

# -----------------------------
# DROP LEAKAGE / USELESS COLUMNS
# -----------------------------
drop_cols = [c for c in df.columns if c.startswith("Computer_")]
drop_cols += ["Unnamed: 0.2", "SystemTime"]

df = df.drop(columns=drop_cols, errors="ignore")

# -----------------------------
# GROUP BY EXECUTION INSTANCE
# -----------------------------
group_key = ["EventRecordID", "ProcessId"]

labels = df[group_key + ["Label"]].drop_duplicates()
df_feat = df.drop(columns=["Label"])

agg_df = df_feat.groupby(group_key).sum().reset_index()
final_df = agg_df.merge(labels, on=group_key, how="left")

final_df.to_csv("LMD-2023_aggregated_by_execution.csv", index=False)


print("Final shape:", final_df.shape)
print(final_df.head())
