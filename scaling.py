import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("log_transformed_patient.csv")


scaler = StandardScaler()

scaled_data = scaler.fit_transform(df)


df_scaled = pd.DataFrame(scaled_data, columns=df.columns)

df_scaled.to_csv("scaled_patient.csv", index=False)
print(" Scaled dataset saved as scaled_patient.csv")
print(" Shape:", df_scaled.shape)
