from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data= pd.read_csv("Master_Climate_Justice_1990_2007.csv")
cols_co2 = ['coal_co2', 'oil_co2', 'gas_co2', 'cement_co2', 'flaring_co2']
X_co2 = data[cols_co2]
# On utilise les sources de CO2 originales 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_co2)

inertia = []
silhouette = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertia.append(km.inertia_)
    silhouette.append(silhouette_score(X_scaled, labels))

# Visualisation (2 graphiques)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1); plt.plot(K_range, inertia, 'bx-'); plt.title('Méthode du Coude')
plt.subplot(1, 2, 2); plt.plot(K_range, silhouette, 'rx-'); plt.title('Score de Silhouette')
plt.show()

bic = []
for k in K_range:
    gmm = GaussianMixture(n_components=k, random_state=42)
    gmm.fit(X_scaled)
    bic.append(gmm.bic(X_scaled))

plt.plot(K_range, bic, 'gx-'); plt.title('BIC pour GMM (Chercher le minimum)'); plt.show()

neigh = NearestNeighbors(n_neighbors=2)
nbrs = neigh.fit(X_scaled)
distances, indices = nbrs.kneighbors(X_scaled)
distances = np.sort(distances[:, 1], axis=0)

plt.plot(distances); plt.title('k-distance Plot (Chercher le coude pour Epsilon)'); plt.show()

# Après avoir fixé les paramètres k=4 gmm=8 eps=0.4
labels_km = KMeans(n_clusters=4).fit_predict(X_scaled)
labels_gmm = GaussianMixture(n_components=8).fit_predict(X_scaled)
labels_db = DBSCAN(eps=0.4).fit_predict(X_scaled)

print(f"ARI KMeans vs GMM : {adjusted_rand_score(labels_km, labels_gmm):.3f}")
print(f"ARI KMeans vs DBSCAN : {adjusted_rand_score(labels_km, labels_db):.3f}")
print(f"ARI GMM vs DBSCAN : {adjusted_rand_score(labels_gmm, labels_db):.3f}")

'''"L'analyse comparative des trois algorithmes (ARI croisé) révèle une structure de données hybride. La forte similarité entre K-Means et DBSCAN (ARI = 0.702) confirme l'existence d'un noyau dense de pays partageant des profils d'émissions similaires (le Cluster 0).

Cependant, le faible accord avec le GMM (ARI < 0.30) souligne que les signatures de pollution ne sont pas de simples amas sphériques. Elles présentent des distributions asymétriques et étirées (confirmées par le Kurtosis élevé de l'ICA). Le GMM capture une dynamique de 'trajectoire énergétique' que les méthodes purement géométriques ou de densité peinent à stabiliser."'''