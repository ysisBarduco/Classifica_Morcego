import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Leitura dos dados
wpc = np.loadtxt("wpc50.dat")

with open("Names.txt", encoding="utf-8") as f:
    nomes = [linha.strip() for linha in f if linha.strip()]

assert wpc.shape[0] == len(nomes), f"Linhas {wpc.shape[0]} | nomes: {len(nomes)}"

df = pd.DataFrame(wpc, index=nomes)
print(df.shape)
print(df.head())

#Normalização dos dados
scaler = StandardScaler()
wpc_norm = scaler.fit_transform(wpc)

df_norm = pd.DataFrame(wpc_norm, index=nomes)
print(df_norm.mean(axis=0)[:5])
print(df_norm.std(axis=0)[:5])