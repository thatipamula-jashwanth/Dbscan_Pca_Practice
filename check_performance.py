import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

df = pd.read_csv("pca_patient_8.csv")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

dbscan = joblib.load("dbscan_model.pkl")

labels = dbscan.labels_

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print(f"Clusters found (excluding noise): {n_clusters}")

if n_clusters > 1:
    score = silhouette_score(X_scaled, labels)
    print(f" Silhouette Score: {score:.4f}")
else:
    print(" Not enough clusters for silhouette score (need at least 2).")
