import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    average_precision_score, roc_auc_score, confusion_matrix,
    classification_report, precision_recall_curve
)
import re

SEED = 0
MAX_ITER = 10          # número máximo de iterações de enriquecimento
K_POS = 5              # máximo de gêneros candidatos revisados por iteração
K_VIZ = 5              # vizinhos do KNN (escolhido após análise de PCA)
LIM_ORG = 0.50         # P individual a partir da qual o organismo vira candidato à revisão
K_NEG = 30             # máximo de gêneros negativos aceitos por iteração
LIM_POS = 0.20         # P média mínima do gênero para ser candidato a positivo
LIM_POS_MIN = 0.15     # P mínima entre os organismos do gênero (consistência)
LIM_NEG = 0.02         # P média máxima do gênero para ser candidato a negativo
TOL_QUEDA = 0.02       # queda tolerada de AUC-PR na validação
PACIENCIA = 2          # iterações consecutivas sem novos positivos antes de parar
N_NEG_FACEIS = 1500
rng = np.random.default_rng(SEED)

# Leitura dos dados
wpc = np.loadtxt("wpc50.dat")

with open("Names.txt", encoding="utf-8") as f:
    nomes = [linha.strip() for linha in f if linha.strip()]

assert wpc.shape[0] == len(nomes), f"Linhas {wpc.shape[0]} | nomes: {len(nomes)}"
nomes_arr = np.array(nomes)
print("Dados:", wpc.shape)

def genero(nome):
    return re.split(r"[ _]", nome.strip())[0].capitalize()

generos = pd.Series([genero(n) for n in nomes])
grupos = generos.values

##grupo supervisado
# extrair generos
generos_morcegos = {
    "Myotis", "Rhinolophus", "Pteropus", "Pipistrellus", "Tadarida", "Murina",
    "Plecotus", "Vespertilio", "Artibeus", "Pteronotus", "Eptesicus",
    "Hipposideros", "Cynopterus", "Rousettus", "Epomophorus", "Nyctalus",
    "Hypsugo", "Lasiurus", "Chalinolobus", "Corynorhinus",
    "Anoura", "Carollia", "Desmodus", "Brachyphylla", "Saccopteryx",
    "Rhinophylla", "Tonatia", "Lophostoma", "Micronycteris", "Sturnira",
    "Vampyrum", "Mystacina"
}

morcegos_avaliacao = {
    "Miniopterus", "Molossus", "Eidolon", "Nycteris", "Megaderma", "Rhinopoma",
    "Noctilio", "Mormoops", "Phyllostomus", "Glossophaga", "Cloeotis", "Nyctimene",
    "Macroglossus", "Eonycteris", "Kerivoula", "Scotophilus", "Barbastella",
    "Otonycteris", "Aselliscus", "Coleura", "Taphozous", "Cheiromeles", "Mops",
    "Chaerephon", "Hylonycteris", "Leptonycteris", "Platalina", "Trachops",
    "Macrotus", "Diphylla", "Diaemus", "Lonchophylla", "Pygoderma", "Uroderma",
}

# mamíferos, eles podem ser usados como negativos difíceis, pois são relativamente próximos dos morcegos
negativos_mamiferos = {
    # roedores
    "Rattus", "Mus", "Peromyscus", "Apodemus", "Tamias",
    # primatas
    "Macaca", "Lepilemur", "Microcebus", "Trachypithecus", "Rhinopithecus", "Chlorocebus",
    # musaranhos (insetívoros, parentes relativamente próximos dos morcegos)
    "Crocidura", "Mogera", "Uropsilus", "Episoriculus",
    # carnívoros
    "Canis", "Panthera", "Leopardus", "Mustela", "Martes", "Ursus",
    # ungulados e outros
    "Bos", "Capra", "Gazella", "Cervus", "Equus", "Sus", "Cephalophus",
    "Tragelaphus", "Lepus", "Manis", "Dasypus", "Balaenoptera",
}

# Revisão taxonômica (pesquisa preliminar) dos gêneros que o modelo sugere como morcego.
# True = morcego confirmado -> vira positivo | False = não é morcego -> vira negativo difícil.
# Gêneros sugeridos e ausentes aqui ficam "pendentes" e são listados ao final para pesquisa.
revisao = {
    # toupeiras/musaranhos, preguiças, monotremados, roedores e outros mamíferos próximos no espaço de atributos
    "Condylura": False, "Scapanulus": False, "Urotrichus": False, "Galemys": False, "Talpa": False,
    "Eozapus": False, "Jaculus": False, "Tachyglossus": False, "Zaglossus": False,
    "Bradypus": False, "Choloepus": False, "Tolypeutes": False, "Priodontes": False,
    "Elephas": False, "Loxodonta": False, "Diceros": False, "Rhinoceros": False,
    # não-mamíferos
    "Treubia": False, "Rhipicephalus": False, "Candida": False, "Cyanoptyche": False,
    "Helicosporidium": False, "Dictyostelium": False, "Dictyota": False,
}

# define os conjustos rotulados iniciais
mask_morcego = generos.isin(generos_morcegos).values
mask_neg_dificil = generos.isin(negativos_mamiferos).values
mask_oraculo = generos.isin(morcegos_avaliacao).values

print("Positivos:", mask_morcego.sum(), "| Negativos difíceis:", mask_neg_dificil.sum(),
      "| Oráculo no dataset:", mask_oraculo.sum())
assert mask_morcego.sum() > 0, "Nenhum positivo encontrado"
if mask_oraculo.sum() == 0:
    print("AVISO: nenhum gênero do oráculo existe no dataset; a checagem por oráculo é inócua. "
          "A qualidade do enriquecimento é medida pela validação por gênero e pela revisão taxonômica.")

# negativos fáceis: 1 organismo por gênero, excluindo positivos, negativos difíceis e o oráculo (evita rotular morcego como negativo).
resto = np.where(~mask_morcego & ~mask_neg_dificil & ~mask_oraculo)[0]
um_por_genero = (
    pd.DataFrame({"idx": resto, "genero": grupos[resto]})
    .groupby("genero")
    .sample(n=1, random_state=SEED)["idx"]
    .values
)
neg_faceis = rng.choice(
    um_por_genero, size=min(N_NEG_FACEIS, len(um_por_genero)), replace=False
)

y = np.full(len(nomes), -1)   # -1 = não rotulado
y[mask_morcego] = 1
y[mask_neg_dificil] = 0
y[neg_faceis] = 0

tipo = np.full(len(nomes), "nao_rotulado", dtype=object)
tipo[mask_morcego] = "positivo"
tipo[mask_neg_dificil] = "negativo_dificil"
tipo[neg_faceis] = "negativo_facil"

idx_rotulado = np.where(y != -1)[0]
idx_pool = np.where(y == -1)[0]
print("Rotulados:", len(idx_rotulado), "| Pool:", len(idx_pool))
print(pd.Series(tipo).value_counts().to_string())

# Validação
def dividir_validacao(idx_rot, y_all, grp, n_tentativas=100, min_gen_pos_val=2):
    """Escolhe uma divisão por grupo com positivos e negativos nos dois lados."""
    melhor = None
    for s in range(n_tentativas):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=s)
        a, b = next(gss.split(idx_rot, y_all[idx_rot], groups=grp[idx_rot]))
        tr, va = idx_rot[a], idx_rot[b]
        ok = (
            (y_all[tr] == 1).any() and (y_all[tr] == 0).any()
            and (y_all[va] == 1).any() and (y_all[va] == 0).any()
        )
        if not ok:
            continue
        n_gen_pos_val = len(set(grp[va][y_all[va] == 1]))
        if melhor is None or n_gen_pos_val > melhor[2]:
            melhor = (tr, va, n_gen_pos_val)
        if n_gen_pos_val >= min_gen_pos_val:
            break
    if melhor is None:
        raise RuntimeError("Não foi possível obter validação com as duas classes.")
    return melhor[0], melhor[1]

idx_treino, idx_val = dividir_validacao(idx_rotulado, y, grupos)
y_val = y[idx_val]

for nome_c, idx in [("treino", idx_treino), ("validação", idx_val)]:
    print(nome_c, "| positivos:", (y[idx] == 1).sum(), "| negativos:", (y[idx] == 0).sum())
assert set(grupos[idx_treino]).isdisjoint(set(grupos[idx_val])), "Gênero em treino e validação"

# funções
def novo_rf():
    # nome mantido por compatibilidade: agora é um KNN com padronização (z-score)
    return make_pipeline(StandardScaler(),
                         KNeighborsClassifier(n_neighbors=K_VIZ, weights="distance"))

def avaliar(modelo, X, y_true, limiar=0.5, nome=""):
    proba = modelo.predict_proba(X)[:, 1]
    pred = (proba >= limiar).astype(int)
    res = {
        "modelo": nome,
        "precisao": precision_score(y_true, pred, zero_division=0),
        "acuracia": accuracy_score(y_true, pred),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auc_pr": average_precision_score(y_true, proba),
        "auc_roc": roc_auc_score(y_true, proba),
    }
    return res, proba, pred

## Modelo base
rf_base = novo_rf().fit(wpc[idx_treino], y[idx_treino])
res_base, _, pred_val = avaliar(rf_base, wpc[idx_val], y_val, nome="rf_base")
print("\nPrevalência de positivos na validação (AUC-PR do acaso):", y_val.mean().round(3))
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res_base.items()})
print(confusion_matrix(y_val, pred_val))
print(classification_report(y_val, pred_val, target_names=["nao_morcego", "morcego"],
                            zero_division=0))

# diagnostico da avalição com os generos de referencia
p0 = rf_base.predict_proba(wpc[idx_pool])[:, 1]
df_pool = (
    pd.DataFrame({"nome": nomes_arr[idx_pool], "genero": grupos[idx_pool], "p_morcego": p0})
    .sort_values("p_morcego", ascending=False)
    .reset_index(drop=True)
)

df_pool["avaliacao"] = df_pool["genero"].isin(morcegos_avaliacao)
print("\nOrganismos de avaliação no pool:", int(df_pool["avaliacao"].sum()))
print(df_pool.head(20).to_string())
print(df_pool[df_pool["avaliacao"]].head(20).to_string())

## Enriquecimento iterativo
y_atual = y.copy()
idx_treino_atual = idx_treino.copy()
pool = idx_pool.copy()

historico, snapshots, aceitos_log = [], {}, []
pendentes = set()
melhor_auc, melhor_it = -np.inf, 0
iter_sem_pos = 0

for it in range(MAX_ITER + 1):
    # treinar
    rf = novo_rf().fit(wpc[idx_treino_atual], y_atual[idx_treino_atual])

    # avaliar na validação fixa
    res, _, _ = avaliar(rf, wpc[idx_val], y_val, nome=f"it{it}")

    # predizer o pool
    p_pool = rf.predict_proba(wpc[pool])[:, 1]
    dfp = pd.DataFrame({"idx": pool, "genero": grupos[pool], "p": p_pool})

    # métricas do oráculo
    ava = dfp[dfp["genero"].isin(morcegos_avaliacao)]
    top50 = set(dfp.nlargest(50, "p")["genero"])
    res["avaliacao_p_media"] = ava["p"].mean() if len(ava) else np.nan
    res["avaliacao_gen_top50"] = len(top50 & morcegos_avaliacao)
    res["n_pos_treino"] = int((y_atual[idx_treino_atual] == 1).sum())
    res["n_neg_treino"] = int((y_atual[idx_treino_atual] == 0).sum())
    historico.append(res)
    snapshots[it] = (y_atual.copy(), idx_treino_atual.copy(), pool.copy())
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()})

    # parada por degradação
    if res["auc_pr"] > melhor_auc:
        melhor_auc, melhor_it = res["auc_pr"], it
    elif res["auc_pr"] < melhor_auc - TOL_QUEDA:
        print(f"Parada: queda de AUC-PR na iteração {it}. Revertendo para {melhor_it}.")
        break
    if it == MAX_ITER:
        break

    # agregar por gênero
    g = dfp.groupby("genero")["p"].agg(p_med="mean", p_min="min", n="size")

    g["p_max"] = dfp.groupby("genero")["p"].max()
    ja_rev = set(revisao) | set(pendentes)
    cand = g[(((g.p_med >= LIM_POS) & (g.p_min >= LIM_POS_MIN)) | (g.p_max >= LIM_ORG))
             & (~g.index.isin(ja_rev)) & (~g.index.isin(morcegos_avaliacao))]
    cand_pos = cand.sort_values("p_max", ascending=False).head(K_POS)
    # gêneros candidatos ainda sem veredito: ficam pendentes (não entram no treino)
    pendentes.update(cand_pos.index)

    # candidatos já revisados em iterações anteriores continuam valendo: aplica o veredito
    rev_pos = [x for x, v in revisao.items() if v and x in set(dfp["genero"])]
    rev_neg = [x for x, v in revisao.items() if (not v) and x in set(dfp["genero"])]

    # negativos: nunca aceitar gênero de morcegos_avaliacao (são morcegos conhecidos)
    elegiveis_neg = g[(g.p_med <= LIM_NEG) & (~g.index.isin(morcegos_avaliacao))
                      & (~g.index.isin(pendentes))].index.values
    g_neg = (
        rng.choice(elegiveis_neg, size=min(K_NEG, len(elegiveis_neg)), replace=False)
        if len(elegiveis_neg) else np.array([])
    )
    g_neg = np.concatenate([np.array(rev_neg, dtype=object), np.array(g_neg, dtype=object)])

    # revisão
    print("\nCandidatos a positivo:\n", cand_pos.to_string() if len(cand_pos) else "(nenhum)")

    sem_novidade = cand_pos.empty and not rev_pos and len(rev_neg) == 0
    iter_sem_pos = iter_sem_pos + 1 if sem_novidade else 0
    if sem_novidade or iter_sem_pos >= PACIENCIA:
        print("Parada: sem novos candidatos a revisar.")
        break

    # 7. incorporar pseudo-rótulos
    novos_pos = dfp[dfp["genero"].isin(rev_pos)]["idx"].values
    novos_neg = dfp[dfp["genero"].isin(g_neg)]["idx"].values

    y_atual[novos_pos] = 1
    y_atual[novos_neg] = 0
    idx_treino_atual = np.concatenate([idx_treino_atual, novos_pos, novos_neg])
    pool = np.setdiff1d(pool, np.concatenate([novos_pos, novos_neg]))

    aceitos_log.append({
        "iter": it,
        "pos": rev_pos,
        "pendentes_revisao": list(cand_pos.index),
        "neg_revisados": rev_neg,
        "em_avaliacao": [x in morcegos_avaliacao for x in rev_pos],
        "n_neg_generos": len(g_neg),
    })

## Reverter
y_final, idx_treino_final, pool_final = snapshots[melhor_it]
print(f"\nMelhor iteração: {melhor_it} (AUC-PR = {melhor_auc:.3f})")

hist = pd.DataFrame(historico).round(3)
print(hist.to_string())
for a in aceitos_log:
    print(a)

rf_final = novo_rf().fit(wpc[idx_treino_final], y_final[idx_treino_final])
res_final, _, _ = avaliar(rf_final, wpc[idx_val], y_val, nome="final")
print("\nModelo final (validação fixa):", {k: (round(v, 3) if isinstance(v, float) else v)
                                          for k, v in res_final.items()})

# limiar escolhido na validação (maior F1), em vez do 0.5 fixo
p_val = rf_final.predict_proba(wpc[idx_val])[:, 1]
pr, rc, th = precision_recall_curve(y_val, p_val)
f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
LIMIAR = float(th[np.argmax(f1s)]) if len(th) else 0.5
print(f"Limiar de decisão (max F1 na validação): {LIMIAR:.2f}")

p_rest = rf_final.predict_proba(wpc[pool_final])[:, 1]
ranking = (
    pd.DataFrame({"nome": nomes_arr[pool_final], "genero": grupos[pool_final],
                  "p_morcego": p_rest})
    .sort_values("p_morcego", ascending=False)
    .reset_index(drop=True)
)
ranking["avaliacao"] = ranking["genero"].isin(morcegos_avaliacao)
print(ranking.head(30).to_string())
print("\nGêneros pendentes de pesquisa (sugeridos pelo modelo, sem veredito):", sorted(pendentes))

## Classificação final dos 8426 organismos (1 = Morcego, 0 = Outro)
# rotulados -> rótulo supervisionado; restante -> predição do modelo final
classe = np.zeros(len(nomes), dtype=int)
rotulado_final = y_final != -1
classe[rotulado_final] = y_final[rotulado_final]
prob_all = rf_final.predict_proba(wpc)[:, 1]
fora = ~rotulado_final
classe[fora] = (prob_all[fora] >= LIMIAR).astype(int)
# gêneros revisados como não-morcego nunca viram positivo; positivos revisados sempre são
classe[np.isin(grupos, [g_ for g_, v in revisao.items() if not v]) & fora] = 0
indices_pos = np.where(classe == 1)[0]
print(f"\nTotal classificado: {len(classe)} | Morcegos (1): {classe.sum()} | Outros (0): {(classe == 0).sum()}")
print("Pool predito como morcego pelo modelo:", int((classe[fora] == 1).sum()))

## Desempenho no conjunto final classificado (validação cruzada por gênero)
# cada gênero fica inteiro em um único fold; o alvo é a classe final de todos os 8426
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
pred_cv = np.zeros(len(nomes), dtype=int)
for tr, te in sgkf.split(wpc, classe, groups=grupos):
    m = novo_rf().fit(wpc[tr], classe[tr])
    pred_cv[te] = (m.predict_proba(wpc[te])[:, 1] >= LIMIAR).astype(int)
desempenho = {
    "sensibilidade": recall_score(classe, pred_cv),
    "precisao": precision_score(classe, pred_cv, zero_division=0),
    "acuracia": accuracy_score(classe, pred_cv),
    "f1": f1_score(classe, pred_cv),
}
print("\nDesempenho no conjunto final (CV 5-fold por gênero):",
      {k: round(v, 3) for k, v in desempenho.items()})
print(confusion_matrix(classe, pred_cv))
print(classification_report(classe, pred_cv, target_names=["outro", "morcego"], zero_division=0))

## Saídas
hist.to_csv("historico_enriquecimento.csv", index=False)
ranking.to_csv("ranking_pool_final.csv", index=False)
pd.DataFrame({"indice": np.arange(len(nomes)), "nome": nomes_arr, "genero": grupos,
              "rotulo_supervisao": y_final, "classe": classe, "p_morcego": prob_all.round(4)}
             ).to_csv("rotulos_finais.csv", index=False)
pd.DataFrame({"indice": indices_pos, "nome": nomes_arr[indices_pos]}).to_csv(
    "indices_morcegos.csv", index=False)
pd.DataFrame([desempenho]).round(4).to_csv("desempenho_final.csv", index=False)
print("\nArquivos salvos: historico_enriquecimento.csv, ranking_pool_final.csv, "
      "rotulos_finais.csv (classe 0/1 de todos os 8426), indices_morcegos.csv, desempenho_final.csv")
