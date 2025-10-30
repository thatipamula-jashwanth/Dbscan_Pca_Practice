import pandas as pd 

df = pd.read_csv('patient_priority.csv')

print('\n missing values :',df.isnull().sum())

placeholders = ['?', 'NA', 'n/a', 'None', ' ', '-', '--']

for col in df.columns:
    count = df[col].isin(placeholders).sum()
    if count > 0:
        print(f" Placeholder values found in '{col}': {count}")

print("\n Unique value count per column:")
for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")

