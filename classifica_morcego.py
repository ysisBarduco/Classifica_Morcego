import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

## Leitura dos dados
wpc = np.loadtxt("wpc50.dat")

with open("Names.txt", encoding="utf-8") as f:
    nomes = [linha.strip() for linha in f if linha.strip()]

assert wpc.shape[0] == len(nomes), f"Linhas {wpc.shape[0]} | nomes: {len(nomes)}"

df = pd.DataFrame(wpc, index=nomes)
print(df.shape)
print(df.head())

## Normalização dos dados
scaler = StandardScaler()
wpc_norm = scaler.fit_transform(wpc)

df_norm = pd.DataFrame(wpc_norm, index=nomes)
print("\n\nDados Normalizados:")
print(df_norm.mean(axis=0)[:5])
print(df_norm.std(axis=0)[:5])

## Grupo supervisado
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

# mamíferos, eles podem ser usados como negativos difíceis, pois são relativamente próximos dos morcegos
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

## Análise exploratória
pca = PCA(n_components=3, random_state=0)
wpc_pca = pca.fit_transform(wpc_norm)

print("Variância explicada por componente:", pca.explained_variance_ratio_)
print("Variância acumulada (3 PCs):", pca.explained_variance_ratio_.sum())

mask_pos = (y == 1)
mask_neg = (y == 0)
mask_unl = (y == -1)

# verifica se há mais de um agrupamento de generos por morcegos
fig, ax = plt.subplots(figsize=(10, 8))
ax.scatter(wpc_pca[~mask_pos, 0], wpc_pca[~mask_pos, 1], s=4, c="lightgray", alpha=0.3)
for g in sorted(generos[mask_pos].unique()):
    m = (generos.values == g) & mask_pos
    ax.scatter(wpc_pca[m, 0], wpc_pca[m, 1], s=18, label=f"{g} ({m.sum()})")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title("Morcegos por gênero (PCA 2D)")
ax.legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.show()

# verificação quantitativa 
k = 10
nn = NearestNeighbors(n_neighbors= k + 1).fit(wpc_norm)
_, viz = nn.kneighbors(wpc_norm[mask_pos])
viz = viz[:, 1:]

# fração dos k vizinhos que é morcego (usando apenas rótulos conhecidos)
frac_pos = (y[viz] == 1).mean(axis=1)
frac_neg = (y[viz] == 0).mean(axis=1)
frac_unl = (y[viz] == -1).mean(axis=1)
print(f"Vizinhos positivos: {frac_pos.mean():.2%} | negativos: {frac_neg.mean():.2%} | não rotulados: {frac_unl.mean():.2%}")

print(f"Proporção base de positivos: {mask_pos.sum() / len(y):.2%}")

# morcegos sem nenhum vizinho morcego
isolados = np.where(mask_pos)[0][frac_pos == 0]
print([nomes[i] for i in isolados])

## Enriquecimento iterativo com o classificador KNN
# Funções auxiliares
K = 10
LIMIAR = 0.8

def modelo_knn():
    return Pipeline([("sc", StandardScaler()),
                     ("clf", KNeighborsClassifier(n_neighbors=K, weights="distance"))])

def propor_candidatos(y_atual, limiar=LIMIAR):
    """Treina no conjunto rotulado e devolve P(morcego) para os não rotulados."""
    idx_rot = np.where(y_atual != -1)[0]
    idx_unl = np.where(y_atual == -1)[0]
    m = modelo_knn().fit(wpc[idx_rot], y_atual[idx_rot])
    p = m.predict_proba(wpc[idx_unl])[:, 1]
    return idx_unl, p

def tabela_candidatos(idx_unl, p, pmin):
    """Candidatos com P(morcego) >= pmin, ordenados por probabilidade."""
    sel = p >= pmin
    t = pd.DataFrame({"idx": idx_unl[sel], 
                      "p": p[sel], "nome": [nomes[i] for i in idx_unl[sel]], 
                      "genero": [generos[i] for i in idx_unl[sel]]})
    return t.sort_values("p", ascending = False).reset_index(drop = True)

# propor e inspecionar
y_atual = y.copy()
historico = []

idx_unl, p = propor_candidatos(y_atual)
cand =  tabela_candidatos(idx_unl, p, LIMIAR)
print(f"Candidatos (p >= {LIMIAR}): {len(cand)}")
print(cand.groupby("genero").agg(n=("idx", "size"), p_med=("p", "mean")).sort_values("n", ascending = False).to_string())

novos_morcegos = {"Miniopterus", "Molossus"}
novos_negativos = {"Urotrichus"}   

def aplicar_iteracao(y_atual, cand, novos_pos, novos_neg, it, limiar):
    y_novo = y_atual.copy()
    g = cand["genero"]
    idx_pos = cand.loc[g.isin(novos_pos), "idx"].values
    idx_neg = cand.loc[g.isin(novos_neg), "idx"].values
    y_novo[idx_pos] = 1
    y_novo[idx_neg] = 0
    historico.append({"iter": it, "limiar": limiar, "candidatos": len(cand),
                      "pos_add": len(idx_pos), "neg_add": len(idx_neg),
                      "pos_total": int((y_novo == 1).sum()),
                      "neg_total": int((y_novo == 0).sum()),
                      "nao_rot": int((y_novo == -1).sum())})
    return y_novo

y_atual = aplicar_iteracao(y_atual, cand, novos_morcegos, novos_negativos, it=1, limiar=LIMIAR)
print(pd.DataFrame(historico).to_string(index=False))

idx_unl, p = propor_candidatos(y_atual)
cand = tabela_candidatos(idx_unl, p, LIMIAR)
print(f"Candidatos (p >= {LIMIAR}): {len(cand)}")
print(cand.groupby("genero").agg(n=("idx", "size"), p_med=("p", "mean"))
          .sort_values("n", ascending=False).to_string())

# após verificar os gêneros:
novos_morcegos = set()     # preencher
novos_negativos = set()    # preencher
y_atual = aplicar_iteracao(y_atual, cand, novos_morcegos, novos_negativos,
                           it=len(historico) + 1, limiar=LIMIAR)
print(pd.DataFrame(historico).to_string(index=False))
