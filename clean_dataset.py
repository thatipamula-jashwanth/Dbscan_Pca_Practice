import pandas as pd

df = pd.read_csv('patient_priority.csv')

df.drop(columns=['sqno', 'triage'], inplace=True)

cat_cols = ['Residence_type', 'smoking_status']

df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

df.to_csv('cleaned_patient.csv', index=False)
print('Dataset cleaned and saved to cleaned_patient.csv')


