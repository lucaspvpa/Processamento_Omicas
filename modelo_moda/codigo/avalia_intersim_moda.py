"""InterSIM com o protocolo de modelo_novo/codigo/avalia_intersim.py (ARI do k-means em 15 dimensões; imputação 5 folds)."""
import os, sys, numpy as np, pandas as pd
from sklearn.cluster import KMeans; from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moda import MODA
BASE = "/mnt/project-files/modelo_novo"
SETS = [("intersim", f"d0.3_s{s}") for s in (1, 2)] + [("intersim_dificil", "d0.05_s1")] + \
       [("intersim_dificil", f"d{d}_s{s}") for d in ("0.10", "0.20") for s in range(1, 6)]
def km(Z, k, s=0): return KMeans(k, n_init=20, random_state=s).fit_predict(StandardScaler().fit_transform(Z))
L = []
for pasta, nome in SETS:
    p = os.path.join(BASE, pasta, nome)
    V = {m: pd.read_csv(os.path.join(p, f"{m}.csv"), index_col=0) for m in ("met", "rna", "prot")}
    g = pd.read_csv(os.path.join(p, "grupo.csv"), index_col=0)["cluster.id"].values; k = len(set(g))
    Vs = {m: StandardScaler().fit_transform(v.values) for m, v in V.items()}
    m = MODA(rs=(3.0, 10.0, 30.0)).fit(Vs)
    L.append(dict(banco=nome, modelo="MODA", metrica="ARI", valor=ARI(g, km(m.Ztr, k))))
    idx = np.random.default_rng(0).permutation(len(g))
    for f_, te in enumerate(np.array_split(idx, 5)):
        tr = np.setdiff1d(idx, te); Vtr, Vte = {}, {}
        for mm, v in V.items():
            X = v.values; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8; Vtr[mm], Vte[mm] = (X[tr] - mu) / sd, (X[te] - mu) / sd
        mo = MODA(rs=(3.0, 10.0, 30.0)).fit(Vtr)
        for alvo in V:
            pr = mo.prever(alvo, {x: Vte[x] for x in V if x != alvo})
            L.append(dict(banco=nome, modelo="MODA", metrica=f"r2_{alvo}", valor=1 - ((Vte[alvo] - pr) ** 2).sum() / (Vte[alvo] ** 2).sum(), fold=f_))
    print(nome, L[-16]["valor"] if False else [round(l["valor"], 3) for l in L if l["banco"] == nome and l["metrica"] == "ARI"], flush=True)
    pd.DataFrame(L).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resultados_intersim_moda.csv"), index=False)
