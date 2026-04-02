import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# CONFIGURATION
URLS = { #tous sont au format "Long"
    "CO2": "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
    "Energy": "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
    "Gapminder": "https://raw.githubusercontent.com/plotly/datasets/master/gapminder_unfiltered.csv"
}
# Le HDI est local au format "Wide""
PATH_HDI = "HDR23-24_Composite_indices_complete_time_series.csv"
CLEAN_THRESHOLD = 90  # % de vide max
CORR_THRESHOLD = 0.95 # Seuil de corrélation


# FONCTIONS DE TRAITEMENT

def reshape_hdi_to_long(df):
    """
    Transforme le dataset HDI de Wide (années en colonnes) à Long (une colonne Year).
    """
    id_cols = ['iso_code', 'country', 'hdicode','region']
    df_long = df.melt(id_vars=id_cols, var_name='temp_variable', value_name='value')
    df_long['year'] = df_long['temp_variable'].str.extract(r'(\d{4})').astype(float)
    df_long['variable_name'] = df_long['temp_variable'].str.replace(r'_\d{4}', '', regex=True)
    df_long = df_long.drop(columns=['temp_variable'])
    df_final = df_long.pivot_table(index=['iso_code', 'year', 'country', 'hdicode', 'region'], 
                                  columns='variable_name', 
                                  values='value').reset_index()
    df_final.columns.name = None
    return df_final


def clean_basic_columns(df, name, threshold=90):
    """Supprime les colonnes vides et constantes."""
    # 1. Vides
    missing_pct = df.isnull().mean() * 100
    cols_empty = missing_pct[missing_pct > threshold].index.tolist()
    # 2. Constantes
    cols_const = [col for col in df.columns if df[col].nunique() <= 1]
    df_clean = df.drop(columns=list(set(cols_empty + cols_const)))
    print(f"{name:10} : Nettoyage initial terminé (colonnes vides + constantes )({df.shape[1]} -> {df_clean.shape[1]} cols)")
    return df_clean

def remove_redundant_features_with_report(df, name, threshold=0.95):
    df_num = df.select_dtypes(include=[np.number]).drop(columns=['year'], errors='ignore')
    if df_num.empty: return df, []
    corr_matrix = df_num.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    correspondance_data = []
    to_drop = set()
    for col in upper.columns:
        correlated_with = upper.index[upper[col] > threshold].tolist()
        for original in correlated_with:
            correspondance_data.append({
                'Dataset': name,
                'Variable Supprimée': col,
                'Variable Gardée': original,
                'Corrélation': round(upper.loc[original, col], 3)
            })
            to_drop.add(col)
    df_final = df.drop(columns=list(to_drop))
    return df_final, correspondance_data

def give_dataset_gap_iso_code(df_co2,df_gap):
    # On adapte les noms de Gapminder pour qu'ils matchent ceux de CO2 (OWID)
    corrections = {
        'Congo, Dem. Rep.': 'Democratic Republic of Congo',
        'Congo, Rep.': 'Congo',
        'Czech Republic': 'Czechia',
        'Korea, Dem. Rep.': 'North Korea',
        'Korea, Rep.': 'South Korea',
        'Slovak Republic': 'Slovakia',
        'Yemen, Rep.': 'Yemen',
        'Swaziland': 'Eswatini',
        'Timor-Leste': 'Timor',
        'Hong Kong, China': 'Hong Kong',
        'Macao, China': 'Macao',
        'Micronesia, Fed. Sts.': 'Micronesia (country)'
    }
    df_gap['country'] = df_gap['country'].replace(corrections)
    mapping_iso = df_co2[['country', 'iso_code']].drop_duplicates()
    df_gap = pd.merge(df_gap, mapping_iso, on='country', how='left')
    #pays_sans_iso = df_gap[df_gap['iso_code'].isna()]['country'].unique()
    #print(f"Pays Gapminder sans code ISO trouvé : {pays_sans_iso}")
    return df_gap

def expand_and_interpolate(df, start_year=1990, end_year=2007):
    """Force chaque pays à avoir toutes les années et gère les doublons."""
    all_years = list(range(start_year, end_year + 1))
    expanded_dfs = []
    
    # On travaille pays par pays
    for iso, group in df.groupby('iso_code'):
        # --- NOUVEAU : On supprime les doublons (ex: deux lignes pour France 2005) ---
        group = group.drop_duplicates(subset=['year'])
        # On crée un index complet pour ce pays (toutes les années)
        group = group.set_index('year')
        group = group.sort_index()   # important
        group = group.reindex(all_years)
        # On remet l'iso_code et le country (ffill/bfill pour remplir les nouvelles lignes)
        group['iso_code'] = iso
        if 'country' in group.columns:
            group['country'] = group['country'].ffill().bfill()
        # INTERPOLATION : Uniquement sur les colonnes numériques pour éviter les warnings
        numeric_cols = group.select_dtypes(include=[np.number]).columns
        group[numeric_cols] = group[numeric_cols].infer_objects(copy=False).interpolate(method='linear', limit_area='inside')
        expanded_dfs.append(group.reset_index())
        
    return pd.concat(expanded_dfs, ignore_index=True)

def merge_all_sources(df_co2, df_nrj, df_hdi, df_gap):
    """
    Fusionne les 4 datasets sur l'iso_code et l'année.
    L'utilisation de 'inner' garantit qu'on ne garde que l'intersection (1990-2007).
    """
    print("\nFusion des sources en cours...")

    # 1. Fusion CO2 + Energy
    # On utilise des suffixes pour repérer les colonnes en double (comme 'country')
    master = pd.merge(df_co2, df_nrj, on=['iso_code', 'year'], how='inner', suffixes=('', '_drop'))

    # 2. Fusion avec HDI
    master = pd.merge(master, df_hdi, on=['iso_code', 'year'], how='inner', suffixes=('', '_drop'))

    # 3. Fusion avec Gapminder
    master = pd.merge(master, df_gap, on=['iso_code', 'year'], how='inner', suffixes=('', '_drop'))

    # --- NETTOYAGE DES DOUBLONS ---
    # On supprime toutes les colonnes qui finissent par '_drop'
    cols_to_drop = [c for c in master.columns if '_drop' in c]
    master = master.drop(columns=cols_to_drop)
    
    # On s'assure qu'il n'y a qu'une seule colonne 'country' propre
    if 'country_x' in master.columns:
        master = master.rename(columns={'country_x': 'country'}).drop(columns=['country_y'], errors='ignore')

    return master


# PIPELINE D'EXÉCUTION 

def run_etl_pipeline():
    # A. Chargement
    all_mappings = [] # Pour stocker tous les liens de corrélation
    data = {}
    print("Démarrage du chargement...")
    for name, url in URLS.items():
        data[name] = pd.read_csv(url)
    data["HDI"] = pd.read_csv(PATH_HDI, encoding="latin1").rename(columns={'iso3': 'iso_code'})
    data["HDI"] = reshape_hdi_to_long(data["HDI"])
    data["HDI"].to_csv("hdi_clean_ready.csv", index=False)
    # B. Traitement groupé
    processed_data = {}
    for name, df in data.items():
        print(f"\n--- DATASET : {name} ---")
        # 1. ÉTAT INITIAL
        cols_initial = df.columns.tolist()
        print(f"[1] Initial : {len(cols_initial)} colonnes")

        # 2. NETTOYAGE BASIQUE (Vides + Constantes)
        df_basic = clean_basic_columns(df, name, CLEAN_THRESHOLD)
        cols_basic = df_basic.columns.tolist()
        print(f"[2] Après Nettoyage Basique (Colonnes Vides + Constantes): {len(cols_basic)} colonnes")
        # On affiche les colonnes supprimées à cette étape
        suppr_basique = set(cols_initial) - set(cols_basic)
        if suppr_basique:
            print(f"Supprimées (vides/const) : {list(suppr_basique)}")      
        # On stocke les résultats
        processed_data[name] = df_basic
        print("-" * 30)

    return processed_data, all_mappings



if __name__ == "__main__":
    final_datasets, toutes_les_correspondances = run_etl_pipeline()
    
    # 1. Extraction
    df_co2 = final_datasets["CO2"]
    df_nrj = final_datasets["Energy"]
    df_gap = final_datasets["Gapminder"]
    df_hdi = final_datasets["HDI"]

    # 2. Harmonisation des ANNÉES pour TOUT LE MONDE
    print("\nHarmonisation des années...")
    for df in [df_co2, df_nrj, df_gap, df_hdi]:
        df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(0).astype(int)

    # 3. Harmonisation des codes ISO uniquement là où ils existent déjà
    print("Nettoyage des codes ISO existants (CO2, NRJ, HDI)...")
    for df in [df_co2, df_nrj, df_hdi]:
        df['iso_code'] = df['iso_code'].astype(str).str.upper().str.strip()

    # 4. CRÉATION DU code_ISO POUR GAP
    df_gap = give_dataset_gap_iso_code(df_co2, df_gap)
    # Maintenant que Gapminder a son ISO, on le nettoie aussi
    df_gap['iso_code'] = df_gap['iso_code'].astype(str).str.upper().str.strip()

    # 5. FILTRAGE (On ne garde que les ISO de 3 lettres)
    df_co2 = df_co2[df_co2['iso_code'].str.len() == 3]
    df_nrj = df_nrj[df_nrj['iso_code'].str.len() == 3]
    df_hdi = df_hdi[df_hdi['iso_code'].str.len() == 3]
    df_gap = df_gap[df_gap['iso_code'].str.len() == 3]

    # 6. EXTENSION ET INTERPOLATION (On utilise les versions nettoyées)
    print("\n Extension des séries temporelles (1990-2007)...")
    df_co2_ext = expand_and_interpolate(df_co2)
    df_nrj_ext = expand_and_interpolate(df_nrj)
    df_hdi_ext = expand_and_interpolate(df_hdi)
    df_gap_ext = expand_and_interpolate(df_gap)

    # 7. FUSION FINALE
    df_master = merge_all_sources(df_co2_ext, df_nrj_ext, df_hdi_ext, df_gap_ext)
    nans_finaux = df_master.isnull().sum().sum()
    print(f"Nombre total de NaNs dans le fichier  : {nans_finaux}")
    cols_mortes = df_master.columns[df_master.isnull().all()]
    print(f"Colonnes 100% vides, doivent etre supprimées : {list(cols_mortes)}")
    df_master = df_master.drop(columns=cols_mortes)

    # 8. GESTION DES NAWS RESTANTS ET BILAN
    if not df_master.empty:
        # On remplit les derniers petits trous par la médiane
        numeric_cols = df_master.select_dtypes(include=[np.number]).columns
        df_master[numeric_cols] = df_master[numeric_cols].fillna(df_master[numeric_cols].median())
        #df_master = df_master.dropna() au lieu de ca j'ai utiliser le heatmap pour trouver quels sont les variables qui sont presque vides j'ai trouvé continent
        df_master = df_master.drop(columns=['continent'], errors='ignore')
        print("\n" + "="*40)
        print("BILAN DU MASTER DATASET")
        print("="*40)
        print(f"Nombre de lignes   : {df_master.shape[0]}")
        print(f"Nombre de colonnes : {df_master.shape[1]}")
        print(f"Nombre de pays     : {df_master['iso_code'].nunique()}")
        print("="*40)

         # Vérification ultime
        nans_finaux = df_master.isnull().sum().sum()
        print(f"Vérification: Nombre total de NaNs dans le fichier final : {nans_finaux}")
        print(f"Dimensions finales   : {df_master.shape}")
        df_master.to_csv("Master_Climate_Justice_1990_2007.csv", index=False)
        
    else:
        print("Erreur : Le dataset master est vide après fusion.")

    import seaborn as sns
    import matplotlib.pyplot as plt

    plt.figure(figsize=(15, 8))
    sns.heatmap(df_master.isnull(), cbar=False, yticklabels=False, cmap='viridis')
    plt.title("Répartition des NaNs dans le dataset")
    plt.show()
    #Vérification rapide des années communes
    '''print(f"Années CO2 : {df_co2['year'].min()} à {df_co2['year'].max()}")
    print(f"Années HDI : {df_hdi['year'].min()} à {df_hdi['year'].max()}")
    print(f"Années nrj : {df_nrj['year'].min()} à {df_nrj['year'].max()}")
    print(f"Années HDI : {df_gap['year'].min()} à {df_gap['year'].max()}")'''
    
    '''print("Noms des colonnes de co2 :", df_co2.columns.tolist())
    print(df_co2.head())
    print("Noms des colonnes de nrj :", df_nrj.columns.tolist())
    print(df_nrj.head())
    print("Noms des colonnes de gap :", df_gap.columns.tolist())
    print(df_gap.head())
    print("Noms des colonnes de hdi:", df_hdi.columns.tolist())
    print(df_hdi.head())'''



'''
workflow :
Load datasets
Reshape HDI
Clean columns
Harmonize ISO + years
Interpolate time series
Merge datasets
Final NA handling
Save master dataset
'''