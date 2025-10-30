import pandas as pd

df = pd.read_csv("cleaned_patient.csv")

threshold = 0.75 * len(df)


zero_counts = (df == 0).sum()

cols_to_drop = zero_counts[zero_counts > threshold].index


df_filtered = df.drop(columns=cols_to_drop)

print(f" Removed {len(cols_to_drop)} columns with >85% zeros")
print(f" Remaining columns: {df_filtered.shape[1]}")

df_filtered.to_csv("zero_filtered_patient.csv", index=False)
print(" Saved cleaned dataset as zero_filtered_patient.csv")
