import pandas as pd
from sklearn.decomposition import PCA
import numpy as np

df = pd.read_csv("scaled_patient.csv")

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(df.mean(numeric_only=True), inplace=True)

df = df.select_dtypes(include=['float64', 'int64'])
print(" Numeric columns selected:", df.shape[1])

pca = PCA(n_components=8)
pca_result = pca.fit_transform(df)

pca_df = pd.DataFrame(pca_result, columns=[f'PC{i+1}' for i in range(8)])
pca_df.to_csv("pca_patient_8.csv", index=False)


explained_var = pca.explained_variance_ratio_
print("\n Explained Variance Ratio (for each component):")
for i, var in enumerate(explained_var, start=1):
    print(f"PC{i}: {var:.4f}")

print(f"\n Total Variance Explained by 8 components: {sum(explained_var):.4f}")
print(" Saved PCA-transformed data as: pca_patient_8.csv")
