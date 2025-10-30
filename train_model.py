import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import pickle

df = pd.read_csv("pca_patient_8.csv")

df = df.select_dtypes(include=[np.number])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)


dbscan = DBSCAN(eps=0.8, min_samples=4)
labels = dbscan.fit_predict(X_scaled)

with open("dbscan_model.pkl", "wb") as f:
    pickle.dump(dbscan, f)
print(" DBSCAN model saved as dbscan_model.pkl")


df['cluster'] = labels
df.to_csv("dbscan_patient_clusters.csv", index=False)
print(" Clustered dataset saved as dbscan_patient_clusters.csv")

unique, counts = np.unique(labels, return_counts=True)
print("\n Cluster Distribution:")
for u, c in zip(unique, counts):
    print(f"Cluster {u}: {c} points")

plt.figure(figsize=(8, 6))
plt.scatter(df.iloc[:, 0], df.iloc[:, 1], c=df['cluster'], cmap='plasma', s=30)
plt.title('DBSCAN Clusters (using PCA data)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.grid(True)
plt.show()
