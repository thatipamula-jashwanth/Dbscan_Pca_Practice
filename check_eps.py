import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

df = pd.read_csv("pca_patient_8.csv")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

best_eps = None
best_score = -1

print("\n Tuning DBSCAN eps values...\n")

for eps in np.arange(0.1, 2.0, 0.1):
    db = DBSCAN(eps=eps, min_samples=10)
    labels = db.fit_predict(X_scaled)

    mask = labels != -1
    if len(set(labels[mask])) > 1: 
        score = silhouette_score(X_scaled[mask], labels[mask])
        print(f"eps={eps:.2f} | clusters={len(set(labels))-1} | silhouette={score:.4f}")

        if score > best_score:
            best_score = score
            best_eps = eps

print(f"\n Best eps: {best_eps} with silhouette score: {best_score:.4f}")
