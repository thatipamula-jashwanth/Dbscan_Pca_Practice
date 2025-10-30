import pandas as pd 
 
df = pd.read_csv('zero_filtered_patient.csv')

print(' Data summary:', df.describe())

def detect_outliers_iqr(df):
    outlier_counts = {}
    for col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        outlier_counts[col] = len(outliers)
    return outlier_counts

outlier_summary = detect_outliers_iqr(df)
print("\n Outlier count per column (IQR method):")
for k, v in outlier_summary.items():
    print(f"{k}: {v}")