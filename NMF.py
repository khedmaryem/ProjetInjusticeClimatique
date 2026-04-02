import pandas as pd
from sklearn.decomposition import NMF
import matplotlib.pyplot as plt
import seaborn as sns


data= pd.read_csv("Master_Climate_Justice_1990_2007.csv")
cols_info = ['iso_code', 'country', 'year', 'hdicode', 'region']
df_qualitatives = data[cols_info]

# On ne garde que les colonnes numériques pour l'ACP
X = data.drop(columns=cols_info)
# Liste des mots-clés liés aux sources d'énergie
mots_cles = ['coal', 'gas', 'oil', 'nuclear', 'hydro', 'solar', 'wind', 'renewables', 'biofuel','_consumption','_share_energy']

# On cherche les colonnes qui contiennent ces mots
colonnes_candidat = [col for col in X.columns if any(mot in col.lower() for mot in mots_cles)]

#print("Colonnes énergétiques trouvées :")
#print(colonnes_candidat)
colonnes_nmf = [
    'coal_share_energy',
    'gas_share_energy',
    'oil_share_energy',
    'nuclear_share_energy',
    'hydro_share_energy',
    'solar_share_energy',
    'wind_share_energy',
    'biofuel_share_energy'
]
X_nmf=X[colonnes_nmf]


# 1. Préparation des erreurs
errors = []
k_range = range(1, 9) # On teste de 1 à 8 profils (puisqu'on a 8 colonnes)

for k in k_range:
    # On utilise l'initialisation 'nndsvd' qui est plus stable pour les petits k
    model = NMF(
    n_components=k, 
    init='nndsvd', 
    max_iter=20000, 
    tol=1e-4, 
    random_state=42
    )   
    W = model.fit_transform(X_nmf)
    errors.append(model.reconstruction_err_)

# 2. Affichage de la courbe du "Coude"
plt.figure(figsize=(10, 6))
plt.plot(k_range, errors, 'go-', markersize=8)
plt.grid(True, linestyle='--', alpha=0.7)
# AJOUT DE L'EXPLICATION VISUELLE
plt.title("Choix du nombre de profils (k) : Erreur de reconstruction", fontsize=14)
plt.xlabel("Nombre de composants (k)", fontsize=12)
plt.ylabel("Erreur (Norme de Frobenius ||X - WH||)", fontsize=12)
plt.show()

#ON A CHOISI K=4


# On lance la NMF avec k=4
model = NMF(n_components=4, init='nndsvd', random_state=42, max_iter=20000)
W = model.fit_transform(X_nmf)
H = model.components_
# Création du DataFrame pour l'affichage
profils_noms = ['Profil_A', 'Profil_B', 'Profil_C', 'Profil_D']
df_H = pd.DataFrame(H, columns=colonnes_nmf, index=profils_noms)
# Affichage de la Heatmap
plt.figure(figsize=(14, 8)) # On agrandit encore un peu la zone de dessin
# On trace la heatmap
sns.heatmap(df_H, annot=True, cmap='YlGnBu', fmt='.2f', cbar_kws={'label': 'Poids de la variable'})
plt.xticks(rotation=45, ha='right', fontsize=11) # Rotation à 45° et alignement à droite
plt.yticks(rotation=0, fontsize=11) # Garder les Profils bien horizontaux
plt.title("Signature énergétique des 4 Profils (Archétypes)", fontsize=15, pad=20)
# Très important pour ne pas couper les noms en bas de l'image
plt.tight_layout() 
plt.show()

# On crée un DataFrame avec les noms des pays et les scores W
df_W = pd.DataFrame(W, columns=profils_noms, index=data['country'])
# On regroupe par pays pour avoir une valeur moyenne sur la période
df_W_mean = df_W.groupby('country').mean()

print("\nTop 5 des pays 'Pétroliers' (Profil A) :")
print(df_W_mean['Profil_A'].sort_values(ascending=False).head(5))

print("Top 5 des pays 'Gaziers' (Profil B) :")
print(df_W_mean['Profil_B'].sort_values(ascending=False).head(5))

print("\nTop 5 des pays 'Charbonnier' (Profil C) :")
print(df_W_mean['Profil_C'].sort_values(ascending=False).head(5))

print("\nTop 5 des pays 'L'archétype Mixte / Hydro' (Profil D) :")
print(df_W_mean['Profil_D'].sort_values(ascending=False).head(5))

# 1. On prépare un DataFrame propre avec pays, année et les scores NMF (W)
df_evolution = pd.DataFrame(W, columns=profils_noms)
df_evolution['country'] = data['country'].values
df_evolution['year'] = data['year'].values

# 2. On filtre pour ne garder que la Chine
china_data = df_evolution[df_evolution['country'] == 'China'].sort_values('year')

# 3. On trace le graphique
plt.figure(figsize=(10, 6))
plt.plot(china_data['year'], china_data['Profil_C'], marker='s', color='black', linewidth=2, label='Score Profil C (Charbon)')

brazil_data = df_evolution[df_evolution['country'] == 'Brazil'].sort_values('year')

plt.plot(brazil_data['year'], brazil_data['Profil_D'], marker='o', color='green', label='Brésil (Profil Hydro)')

plt.title("Évolution de la dépendance au Charbon : La Chine (1990-2007)", fontsize=14)
plt.xlabel("Année", fontsize=12)
plt.ylabel("Intensité du Profil Charbon (Score NMF)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

# Annotation historique (L'entrée à l'OMC en 2001)
plt.axvline(x=2001, color='red', linestyle=':', label='Entrée OMC (2001)')
plt.legend()

plt.show()
#Question de Justice : Est-ce que le charbon de la Chine est la faute de la Chine, ou la faute des pays riches qui ont délocalisé leurs usines là-bas ?
'''La Chine illustre la Responsabilité : Une croissance dopée au charbon pour alimenter le monde.

Le Brésil illustre la Fragilité : Un modèle plus propre mais puni par un aléa climatique (la sécheresse de 2001).'''

#ON PASSE A LA COMPARAISON ENTRE CHINE ET PAYS RICHES
# 1. On prépare les données avec le code HDI
df_viz = pd.DataFrame(W, columns=profils_noms)
df_viz['country'] = data['country'].values
df_viz['year'] = data['year'].values
df_viz['hdicode'] = data['hdicode'].values

# 2. On sépare la Chine et le groupe des pays riches (Very High HDI)
china_ev = df_viz[df_viz['country'] == 'China'].sort_values('year')

# On calcule la MOYENNE du score Charbon pour tous les pays "Very High" par année
rich_countries_ev = df_viz[df_viz['hdicode'] == 'Very High'].groupby('year')['Profil_C'].mean().reset_index()

# 3. Tracé du graphique comparatif
plt.figure(figsize=(12, 7))

# Courbe de la Chine
plt.plot(china_ev['year'], china_ev['Profil_C'], marker='s', color='black', 
         linewidth=2, label='Chine (Profil Charbon)')

# Courbe des pays riches
plt.plot(rich_countries_ev['year'], rich_countries_ev['Profil_C'], marker='o', color='blue', 
         linewidth=2, label='Moyenne Pays Riches (Very High HDI)')

# Ligne OMC
plt.axvline(x=2001, color='red', linestyle='--', label='Entrée de la Chine à l\'OMC (2001)')

plt.title("Opposition des modèles : Désindustrialisation vs Usine du monde", fontsize=15)
plt.xlabel("Année", fontsize=12)
plt.ylabel("Intensité du Profil Charbon (Score NMF)", fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

'''
C'est une injustice climatique : Le pays qui produit (Chine) porte la responsabilité statistique de la pollution, alors que le pays qui consomme (Pays riches) garde un graphique "tout propre".
Ton analyse NMF utilise les variables share_energy. Comme les pays riches ont délocalisé leurs industries lourdes (acier, ciment, textile) en Chine, ils ne brûlent plus de charbon chez eux. Mathématiquement, leur score sur le "Profil Charbon" est bas, ce qui leur donne cette image de pays "propres".
'''

#DEMONSTARTION POUR DIRE QUE Rappel : carbon_transfer = Consommation - Production
#Chiffre Négatif (-) : Le pays produit plus de CO2 qu'il n'en consomme. C'est l'usine du monde. Il "exporte" de la pollution vers les autres.
#Chiffre Positif (+) : Le pays consomme plus qu'il ne produit. Il "importe" de la pollution cachée dans les objets.
# Calculer la différence entre consommation et production
data['carbon_transfer'] = data['consumption_co2'] - data['co2']

# Comparer la moyenne des pays riches vs la Chine
print("Comparer la moyenne des pays riches vs la Chine selon la formule ( carbon_transfer = Consommation - Production )")
print(data.groupby('hdicode')['carbon_transfer'].mean())