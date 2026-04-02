import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt

data= pd.read_csv("Master_Climate_Justice_1990_2007.csv")

cols_info = ['iso_code', 'country', 'year', 'hdicode', 'region']
df_qualitatives = data[cols_info]

# On ne garde que les colonnes numériques pour l'ACP
X = data.drop(columns=cols_info)
print(f"Forme de la matrice pour l'ACP : {X.shape}") 
print(f"NaN détectés avant nettoyage : {X.isnull().sum().sum()}")
# Forme de la matrice pour l'ACP : (2394, 228)
# Affiche les 10 colonnes qui ont le plus de NaNs

# Standardisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Application de l'ACP
pca = PCA() 
X_pca = pca.fit_transform(X_scaled)

# Analyse de la variance (Eboulis des valeurs propres)
variance_explained = pca.explained_variance_ratio_ * 100
# Calcul de la variance cumulée
cum_sum = np.cumsum(pca.explained_variance_ratio_) * 100
# Trouver le nombre d'axes pour des seuils précis
n_70 = np.argmax(cum_sum >= 70) + 1
n_80 = np.argmax(cum_sum >= 80) + 1
n_90 = np.argmax(cum_sum >= 90) + 1

print(f"Pour garder 70% d'info : {n_70} axes")
print(f"Pour garder 80% d'info : {n_80} axes")
print(f"Pour garder 90% d'info : {n_90} axes")


plt.figure(figsize=(10, 6))
# Dessin des barres et de l'escalier avec des marqueurs 'o'
plt.bar(range(1, 11), variance_explained[:10], alpha=0.5, align='center', label='Variance individuelle')
plt.step(range(1, 11), cum_sum[:10], where='mid', label='Variance cumulée', marker='o')
# AJOUT DE LA GRILLE (Les "carreaux")
plt.grid(True, linestyle='--', alpha=0.7)
# AJOUT D'UNE LIGNE DE SEUIL (ex: 80%)
plt.axhline(y=80, color='r', linestyle='-', label='Seuil 80%')
# Annotation du coude (optionnel)
plt.annotate('Coude ?', xy=(2, cum_sum[1]), xytext=(4, cum_sum[1]-10),
             arrowprops=dict(facecolor='black', shrink=0.05))
plt.title("Éboulis des valeurs propres (Zoom sur les 10 premiers axes)")
plt.xlabel("Nombre de composantes")
plt.ylabel("% de variance expliquée")
plt.xticks(range(1, 11)) # Pour voir les chiffres 1, 2, 3... en bas
plt.legend(loc='best')
plt.show()



#--------------------ACP AVEC 2 AXES ------------------

# On récupère les coordonnées des 2 premiers axes
# PC1 sera sur l'axe X, PC2 sur l'axe Y
plt.figure(figsize=(12, 8))
sns.scatterplot(
    x=X_pca[:, 0], 
    y=X_pca[:, 1], 
    hue=df_qualitatives['hdicode'], # On colorie par niveau de développement
    palette='viridis',
    alpha=0.6
)
plt.title("Projection des pays sur les 2 premiers axes de l'ACP")
plt.xlabel(f"PC1 - {variance_explained[0]:.1f}% de variance")
plt.ylabel(f"PC2 - {variance_explained[1]:.1f}% de variance")
plt.axhline(0, color='black', linestyle='--', alpha=0.3)
plt.axvline(0, color='black', linestyle='--', alpha=0.3)
plt.legend(title="Niveau HDI")
plt.grid(True, alpha=0.3)
plt.show()


# 1. Calcul des corrélations (Loadings) ca marche pas -> trop de variables on arrive pas a lire les variables a droite et en haut

# On multiplie les composantes par la racine carrée des valeurs propres (explained_variance_)
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
contributions = pd.DataFrame({
    'Variable': X.columns,
    'PC1 (Horizontal)': loadings[:, 0],
    'PC2 (Vertical)': loadings[:, 1]
})

print("VARIABLES QUI TIRANT VERS LA DROITE (Richesse/Pollution?) :")
print(contributions.sort_values(by='PC1 (Horizontal)', ascending=False).head(10))

print("\nVARIABLES QUI TIRANT VERS LA GAUCHE (Vulnérabilité?) :")
print(contributions.sort_values(by='PC1 (Horizontal)', ascending=True).head(10))

'''
"L'Axe 1 (PC1) est l'axe majeur de variabilité. Il exprime l'opposition 'Richesse/Émissions' contre 'Vulnérabilité sociale'.
D'un côté, nous avons les variables de puissance économique et climatique (PIB et CO2 > 0.95), et de l'autre, les indicateurs de précarité (Mortalité maternelle, Inégalités de genre).
Cet axe définit donc parfaitement la Justice Climatique : il sépare les pays responsables du réchauffement des pays qui subissent des fragilités de développement."
Parce que la Justice Climatique, c'est exactement ça :

D'un côté (à droite), ceux qui ont l'argent et qui ont causé le problème (CO2).

De l'autre (à gauche), ceux qui n'ont pas d'argent et qui sont les plus vulnérables aux chocs (santé fragile, peu de ressources).

-----------    PLUS DE DETAILS   -----------
C'est l'Axe 1 (PC1 - Horizontal) qui capture le mieux cette opposition.

Voici l'analyse simple à présenter :

1. Le pôle "Richesse et Responsabilité" (À DROITE)
Sur la partie positive de l'axe PC1 (scores proches de 1.0), on trouve un bloc de variables inséparables :

Richesse absolue : gdp (0.979) — c'est la corrélation la plus forte.

Énergie : electricity_generation (0.972) et primary_energy_consumption (0.972).

Pollution : total_ghg (0.968) et co2 (0.950).

Conclusion : Plus un pays est à droite sur cet axe, plus il est riche, consomme de l'énergie et pollue massivement. C'est l'axe de la "Puissance Industrielle".

2. Le pôle "Vulnérabilité" (À GAUCHE)
À l'opposé total (valeurs négatives sur PC1), on trouve les indicateurs de fragilité sociale et énergétique :

Fragilité Sociale : mmr (Taux de mortalité maternelle) et abr (Taux de natalité chez les adolescentes).

Inégalité : gii (Indice d'inégalité de genre).

Dépendance : fossil_share_energy (part des fossiles).

Conclusion : Ces variables "tirent" vers la gauche. Cela signifie mathématiquement que la richesse et la pollution s'opposent aux problèmes de santé et d'inégalité. Un pays qui a un fort taux de mortalité maternelle (mmr) se retrouvera mécaniquement à gauche, loin du PIB et du CO2.
'''