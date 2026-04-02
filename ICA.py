

from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
import pandas as pd
import matplotlib.pyplot as plt
import ACP as acp
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

data= pd.read_csv("Master_Climate_Justice_1990_2007.csv")

# 1. Sélection des sources de CO2 (Mix CO2)
cols_co2 = ['coal_co2', 'oil_co2', 'gas_co2', 'cement_co2', 'flaring_co2']
X_co2 = data[cols_co2]
for n in range(2,6):

    ica = FastICA(n_components=n, random_state=42)
    S = ica.fit_transform(X_co2)

    k = np.mean(np.abs(kurtosis(S)))
    print("Composantes:", n, "Kurtosis moyen:", k)
# 2. Application de l'ICA (on cherche 4 facteurs indépendants)
ica = FastICA(n_components=4, random_state=42)
S_ica = ica.fit_transform(X_co2) # calcule les composantes indépendantes.

if __name__ == "__main__":
    A_ica = ica.mixing_ # La matrice de mélange :indique comment chaque facteur contribue aux sources CO₂.
    # 3. Calcul du Kurtosis (Mesure de non-gaussianité)
    # Plus le chiffre est loin de 0, plus l'ICA est pertinente
    kurt_values = [kurtosis(S_ica[:, i]) for i in range(S_ica.shape[1])]
    print("KURTOSIS des composantes ICA (doit être élevé) :")
    for i, k in enumerate(kurt_values):
        print(f"Composante {i+1} : {k:.2f}")

    # Comparaison visuelle
    plt.figure(figsize=(12, 5))

    # Graphique ACP
    plt.subplot(1, 2, 1)
    plt.scatter(acp.X_pca[:, 0], acp.X_pca[:, 1], alpha=0.5)
    plt.title("ACP (Axes de Variance)")

    # Graphique ICA
    plt.subplot(1, 2, 2)
    plt.scatter(S_ica[:, 0], S_ica[:, 1], alpha=0.5, color='orange')
    plt.title("ICA (Facteurs Indépendants)")

    plt.show()

    # On crée un DataFrame pour interpréter les 4 facteurs
    # Rappel : cols_co2 = ['coal_co2', 'oil_co2', 'gas_co2', 'cement_co2', 'flaring_co2']

    df_mixing = pd.DataFrame(
        ica.mixing_, 
        index=cols_co2, 
        columns=['Facteur_1', 'Facteur_2', 'Facteur_3', 'Facteur_4']
    )

    # On affiche les poids (plus le chiffre est grand, plus la source domine le facteur)
    print("\nDÉCODAGE DES SIGNATURES (Mixing Matrix) :")
    print(df_mixing.round(3))

    # Optionnel : Une petite Heatmap pour y voir plus clair
    import seaborn as sns
    plt.figure(figsize=(10, 6))
    sns.heatmap(df_mixing, annot=True, cmap='RdYlGn_r', center=0)
    plt.title("Quelle source de CO2 définit quel facteur ?")
    plt.show()
'''
1. La structure du Mix CO2 : Un mélange de facteurs ?
OUI. Regarde le graphique orange (ICA) : les points ne forment pas un nuage informe, mais des "branches" ou des "tentacles" qui partent du centre vers des directions précises.

Chaque branche représente un facteur indépendant (une signature).

Un pays situé au bout d'une branche est "pur" dans son comportement (ex: il ne pollue que par le charbon). Un pays au centre utilise un mélange de tout.

Conclusion : L'ICA a réussi à "dé-mélanger" les données pour isoler des logiques industrielles distinctes (charbon, pétrole, gaz, etc.).

2. Vérification de la non-gaussianité (Kurtosis)
Tes résultats précédents montraient un Kurtosis de 178. Regarde ton graphique orange :

La majorité des points est concentrée au centre (le "pic" de la distribution).

Quelques points s'envolent très loin vers les bords (les "queues" de la distribution).

Preuve : Cette forme en "étoile" avec des points isolés très loin est la signature visuelle d'une distribution non-gaussienne. Si les données étaient normales (en cloche), tu aurais un disque flou au milieu, pas des branches.

3. Comparaison avec l’ACP : Sont-elles différentes ?
TOTALEMENT. * L'ACP (Bleu) : Elle montre un axe horizontal géant. C'est l'axe de la "Taille". Elle te dit juste que certains pays sont d'énormes pollueurs et d'autres non. Toutes les sources de CO2 sont "écrasées" ensemble sur cet axe de richesse.

L'ICA (Orange) : Elle a "tourné" les axes pour trouver les causes. Elle ne regarde pas qui est le plus gros, mais quelle est la source dominante. Elle sépare ce que l'ACP mélange.
Absolument. Dans l'ACP, tu as un axe "Richesse/Pollution" flou. Dans l'ICA, grâce à ta Heatmap, tu peux dire : "La composante 3 est le Signal du Charbon". C'est beaucoup plus précis pour désigner des responsabilités climatiques.
>>Tu peux conclure que le système climatique mondial entre 1990 et 2007 n'est pas un bloc uni, mais une addition de signatures énergétiques. La plus violente statistiquement (le plus haut Kurtosis) est celle du Charbon, que l'ICA a parfaitement isolée. Les pays riches se cachent dans le "nuage central" de l'étoile (mix varié), tandis que les pays en transition rapide (Chine) créent les branches extrêmes.
'''