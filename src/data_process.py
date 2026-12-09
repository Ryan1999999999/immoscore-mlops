import os

import numpy as np
import pandas as pd
import yaml

TARGET = "SalePrice"

with open("params.yaml") as f:
    params = yaml.safe_load(f)["process"]

df = pd.read_csv("data/raw/data.csv")

# Étape 3 : variables numériques, lignes incomplètes supprimées
df_num = df.select_dtypes(include=[np.number])
n_avant = len(df_num)
df_num = df_num.dropna()
print(f"Lignes : {n_avant} -> {len(df_num)} ({n_avant - len(df_num)} supprimées)")

# Id est un simple numéro de ligne
df_num = df_num.drop(columns=["Id"], errors="ignore")

# Filtre : on garde les variables assez corrélées avec la cible
corr = df_num.corr()[TARGET].abs()
cols = corr[corr >= params["corr_threshold"]].index.tolist()
df_out = df_num[cols]
print(f"Seuil {params['corr_threshold']} : {len(cols) - 1} variables + cible")

os.makedirs("data/processed", exist_ok=True)
df_out.to_csv("data/processed/dataset.csv", index=False)
# test
