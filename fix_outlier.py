import pandas as pd
import numpy as np

df = pd.read_csv('zero_filtered_patient.csv')

if 'diabetes_pedigree' in df.columns and df['diabetes_pedigree'].nunique() == 1:
    df.drop(columns=['diabetes_pedigree'], inplace=True)
    print(" Dropped constant column: diabetes_pedigree")
else:
    print('no need to remove diabetes_pedigree')

cols_to_log = [
    'cholesterol',
    'plasma glucose',
    'insulin',
    'bmi'
]

for col in cols_to_log:
    if col in df.columns:
        df[col] = np.log1p(df[col])

print(f" Log transform applied to: {cols_to_log}")

df.to_csv("log_transformed_patient.csv", index=False)
print(" Saved as log_transformed_patient.csv")
print(" Final Shape:", df.shape)