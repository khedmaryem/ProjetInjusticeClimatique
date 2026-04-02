from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import linear_sum_assignment
import numpy as np
import pandas as pd
from sklearn.decomposition import FastICA


data= pd.read_csv("Master_Climate_Justice_1990_2007.csv")
cols_co2 = ['coal_co2', 'oil_co2', 'gas_co2', 'cement_co2', 'flaring_co2']
X_co2 = data[cols_co2]
ica = FastICA(n_components=4, random_state=42)
S_ica = ica.fit_transform(X_co2) 
# --- ÉTAPE 1 : Préparer la "Vérité Terrain" ---
# 1. Label HDI existant
le = LabelEncoder()
true_labels_hdi = le.fit_transform(data['hdicode'].fillna('Unknown'))
#LabelEncoder transforme les mots de hdi en numéros : 0, 1, 2, 3.

# --- ÉTAPE 2 : Clustering Non-Supervisé (sur les scores ICA) ---
# On utilise n=4 car on a 4 classes HDI et 4 classes PIB
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(S_ica) # S_ica contient tes 4 composantes indépendantes pour chaque pays

# --- ÉTAPE 3 : Évaluation par l'ARI ---
ari_hdi = adjusted_rand_score(true_labels_hdi, cluster_labels)

print(f"Score ARI (ICA vs HDI) : {ari_hdi:.3f}")

# --- ÉTAPE 4 : Alignement "Hongrois" (Pour faire correspondre les clusters aux noms) ---
def get_best_alignment(true_labels, pred_labels):
    cm = confusion_matrix(true_labels, pred_labels)
    # L'algorithme hongrois trouve le coût minimal (on inverse pour maximiser l'accord)
    row_ind, col_ind = linear_sum_assignment(-cm)
    return cm, col_ind

cm, alignment = get_best_alignment(true_labels_hdi, cluster_labels)
print("\nAlignement des clusters :")
for i, cluster_idx in enumerate(alignment):
    print(f"Le Cluster {cluster_idx} correspond le mieux au label HDI : {le.inverse_transform([i])[0]}")

#la richesse d'un pays ne définit pas sa manière de polluer car ARI=0.001
#Cela signifie que le niveau de développement humain (HDI) ne permet absolument pas de prédire le style de pollution d'un pays.
# Créer un tableau croisé pour voir la répartition réelle
df_check = pd.DataFrame({'Cluster': cluster_labels, 'HDI': data['hdicode']})
print("\nRÉPARTITION RÉELLE DES PAYS PAR CLUSTER :")
print(pd.crosstab(df_check['Cluster'], df_check['HDI']))


# --- ANALYSE DES SIGNATURES DES CLUSTERS ---

# On calcule la moyenne de chaque source de CO2 par cluster
# cluster_labels vient de ton KMeans.fit_predict(S_ica)
cols_co2 = ['coal_co2', 'oil_co2', 'gas_co2', 'cement_co2', 'flaring_co2']

df_results = data.copy()
df_results['cluster'] = cluster_labels

# Moyenne des émissions par cluster
means_co2 = df_results.groupby('cluster')[cols_co2].mean()

print(" SIGNATURE ÉNERGÉTIQUE MOYENNE PAR CLUSTER :")
print(means_co2.round(2))

# Pour chaque cluster, on regarde les pays les plus représentatifs (Top 5)
for c in range(4):
    print(f"\n Pays typiques du Cluster {c} :")
    # On regarde les pays qui ont le plus gros score dans ce cluster
    print(df_results[df_results['cluster'] == c]['country'].unique()[:8])

# On utilise 'gdp' au lieu de 'gdp_per_capita'
# pd.qcut coupe tes données en 4 groupes de taille égale (les quartiles)
data['pib_classes'] = pd.qcut(data['gdp'], q=4, labels=['Pauvre', 'Moyen-', 'Moyen+', 'Riche'])

# On transforme ces classes en numéros pour l'ARI
le_pib = LabelEncoder()
true_labels_pib = le_pib.fit_transform(data['pib_classes'])

# Calcul de l'ARI pour le PIB
ari_pib = adjusted_rand_score(true_labels_pib, cluster_labels)
print(f"Score ARI (ICA vs PIB Total) : {ari_pib:.3f}")
#La richesse des citoyens n'influence pas la pollution
#Deux pays peuvent avoir le même PIB (ex: Japon et Allemagne), mais des signatures ICA totalement différentes
#Resume:On classe les pays par "Style de Pollution" plutôt que par "Niveau de Richesse" ou par "le bonheur"
'''Si on disait juste "les riches polluent plus", on n'apprendrait rien de nouveau. En utilisant l'ICA et le Clustering, tu découvres des choses plus injustes :

L'Injustice de la "Trajectoire" : Tu as des pays avec le même HDI (ex: "High") qui sont dans des clusters différents. L'un est dans le Cluster 3 (Gaz) et l'autre dans le Cluster 2 (Pétrole).

Le Verdict : Cela veut dire que le développement n'oblige pas à polluer d'une certaine façon. Certains pays font des choix (ou subissent des ressources) beaucoup plus "sales" que d'autres à richesse égale.

Le cas des pays pauvres (Low HDI) : Ils ne sont pas juste "spécialisés" dans une pollution moins forte. Ils sont exclus des signatures industrielles. Ils n'ont même pas assez d'industrie pour avoir une "couleur" énergétique.'''
#On passe de la question "Combien je pollue"---> "Comment je pollue"