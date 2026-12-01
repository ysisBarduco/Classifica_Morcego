import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import re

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
print("\n\nDados Normalizados:")
print(df_norm.mean(axis=0)[:5])
print(df_norm.std(axis=0)[:5])

##grupo supervisado
# extrair genero

def genero(nome):
    return re.split(r"[ _]", nome.strip())[0].capitalize()

print("\n\ngêneros mais frequentes:")
generos = pd.Series([genero(n) for n in nomes])
print(generos.value_counts().head(30))   # gêneros mais frequentes no dataset

# busca
print("\n\nBusca por gêneros de morcegos:")
generos_morcegos = {
    "Myotis", "Rhinolophus", "Pteropus", "Pipistrellus", "Tadarida", "Murina",
    "Plecotus", "Vespertilio", "Artibeus", "Pteronotus", "Eptesicus",
    "Hipposideros", "Cynopterus", "Rousettus", "Epomophorus", "Nyctalus",
    "Hypsugo", "Lasiurus", "Chalinolobus", "Corynorhinus",
    "Anoura", "Carollia", "Desmodus", "Brachyphylla", "Saccopteryx",
    "Rhinophylla", "Tonatia", "Lophostoma", "Micronycteris", "Sturnira",
    "Vampyrum", "Mystacina",
}

mask_morcego = generos.isin(generos_morcegos).values
print("Positivos encontrados:", mask_morcego.sum())
print(generos[mask_morcego].value_counts())
print("\n\n")

print("\n\nOutros gêneros de morcegos:")
print([n for n in nomes if "Myotis" in n][:10])

# com pandas (df tem os nomes como índice)
print(df.index[df.index.str.contains("bat", case=False)])

# vetor para guardar se é ou não morcego
y = np.full(len(nomes), -1)      # -1 = não rotulado
y[mask_morcego] = 1

# mamíferosd, eles podem ser usados como negativos difíceis, pois são relativamente próximos dos morcegos
negativos_mamiferos = {
    # roedores
    "Rattus", "Mus", "Peromyscus", "Apodemus", "Tamias",
    # primatas
    "Macaca", "Lepilemur", "Microcebus", "Trachypithecus", "Rhinopithecus", "Chlorocebus",
    # musaranhos (insetívoros, parentes relativamente próximos dos morcegos)
    "Crocidura",
    # carnívoros
    "Canis", "Panthera", "Leopardus", "Mustela", "Martes", "Ursus",
    # ungulados e outros
    "Bos", "Capra", "Gazella", "Cervus", "Equus", "Sus", "Cephalophus",
    "Tragelaphus", "Lepus", "Manis", "Dasypus", "Balaenoptera",
}

rng = np.random.default_rng(0)

mask_neg_dificil = generos.isin(negativos_mamiferos).values

# fáceis: nem morcego, nem mamífero conhecido
resto = np.where(~mask_morcego & ~mask_neg_dificil)[0]
neg_faceis = rng.choice(resto, size=1500, replace=False)

y = np.full(len(nomes), -1)
y[mask_morcego] = 1
y[mask_neg_dificil] = 0
y[neg_faceis] = 0

print("Positivos:", (y == 1).sum(), "| Negativos:", (y == 0).sum(), "| Não rotulados:", (y == -1).sum())