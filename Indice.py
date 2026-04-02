''' L'Indice de Décalage par les RangsPlutôt que de diviser les valeurs brutes,
 on va comparer le classement (le rang de 0 à 100%) d'un pays sur la pollution par rapport à
   son classement sur le développement.La Formule Mathématique :
   IJC = Percentile(CO_2) - Percentile(HDI)
   Comment le lire ?
   IJC = 0 (Équilibre) : Le pays est au 70ème centile pour la pollution et au 70ème centile pour le HDI. 
   Son niveau de pollution correspond exactement à son niveau de développement social.
   IJC > 0 (Injustice / Inefficacité) : Le pays pollue plus que son rang social ne le justifie. 
   Exemple : Un pays est dans le Top 10% des pollueurs (90ème centile), mais dans les 40% les 
   plus pauvres (40ème centile). $90 - 40 = +50$. C'est un décalage immense.
   IJC < 0 (Sobriété / Vertu) : Le pays a un HDI très élevé (ex: 90ème centile) mais pollue 
   très peu (ex: 30ème centile). $30 - 90 = -60$.Pourquoi c'est le meilleur indice pour ton énoncé ?
     L'énoncé demande de mesurer un "décalage". La soustraction de centiles est la définition statistique
       exacte d'un décalage entre deux variables qui n'ont pas la même unité.'''

from sklearn.manifold import TSNE
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import FastICA
from sklearn.cluster import KMeans

data= pd.read_csv("Master_Climate_Justice_1990_2007.csv")
cols_co2 = ['coal_co2', 'oil_co2', 'gas_co2', 'cement_co2', 'flaring_co2']
X_co2 = data[cols_co2]
ica = FastICA(n_components=4, random_state=42)
S_ica = ica.fit_transform(X_co2) 
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(S_ica) 
# --- 1. CRÉATION DE L'INDICE DE DÉCALAGE (IJC) ---
# Calcul du total CO2
data['total_co2'] = data[cols_co2].sum(axis=1)

# Calcul des percentiles (de 0 à 100) pour chaque pays
data['pct_co2'] = data['total_co2'].rank(pct=True) * 100
data['pct_hdi'] = data['hdi'].rank(pct=True) * 100 # Assure-toi d'utiliser la colonne numérique du HDI, pas le texte

# Calcul du décalage
data['IJC_Decalage'] = data['pct_co2'] - data['pct_hdi']

# --- 2. PROJECTION t-SNE ---
# On projette les composantes indépendantes (les "signatures")
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(S_ica)

data['tsne_1'] = X_tsne[:, 0]
data['tsne_2'] = X_tsne[:, 1]

# --- 3. VISUALISATION EN 3 PANNEAUX ---
fig, axes = plt.subplots(1, 3, figsize=(22, 6))


# Panneau 1 : Les Régions Géographiques
sns.scatterplot(ax=axes[0], data=data, x='tsne_1', y='tsne_2', hue='region', palette='tab10') # Remplace 'region' par le vrai nom de ta colonne
axes[0].set_title("1. Les Régions Géographiques")

# Panneau 2 : Les Signatures Industrielles (Clusters ICA)
sns.scatterplot(ax=axes[1], data=data, x='tsne_1', y='tsne_2', hue=cluster_labels, palette='Set1')
axes[1].set_title("2. Les Signatures (Clusters)")

# Panneau 3 : L'Indice de Justice (Le Décalage)
# On utilise une palette divergente (Bleu = Vertueux/Sobre, Rouge = Injuste/Pollueur excessif)
scatter = axes[2].scatter(data['tsne_1'], data['tsne_2'], 
                          c=data['IJC_Decalage'], 
                          cmap='RdBu_r', # Rouge-Bleu inversé
                          vmin=-50, vmax=50) # On bloque l'échelle pour bien voir les contrastes
fig.colorbar(scatter, ax=axes[2], label='Décalage (Centile CO2 - Centile HDI)')
axes[2].set_title("3. L'Indice de Justice Climatique (IJC)")

plt.tight_layout()
plt.show()

# --- 4. PREUVE PAR L'EXEMPLE (POUR LE RAPPORT) ---
print("\n🔴 TOP 5 DES PAYS LES PLUS 'INJUSTES' (Polluent trop pour leur HDI) en 2007 :")
print(data[data['year'] == 2007].sort_values(by='IJC_Decalage', ascending=False)[['country', 'pct_co2', 'pct_hdi', 'IJC_Decalage']].head(5))

print("\n🔵 TOP 5 DES PAYS LES PLUS 'SOBRES' (Haut HDI, Faible Pollution) en 2007 :")
print(data[data['year'] == 2007].sort_values(by='IJC_Decalage', ascending=True)[['country', 'pct_co2', 'pct_hdi', 'IJC_Decalage']].head(5))
