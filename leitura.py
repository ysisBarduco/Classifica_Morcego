import numpy as np
import pandas as pd

wpc = np.loadtxt("wpc50.dat")

with open("Names.txt", encoding="utf-8") as f:
    nomes = [linha.strip() for linha in f if linha.strip()]

assert wpc.shape[0] == len(nomes), f"Linhas {wpc.shape[0]} | nomes: {len(nomes)}"

df = pd.DataFrame(wpc, index=nomes)
print(df.shape)
print(df.head())