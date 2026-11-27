"""Saídas interpretáveis do MODA num banco (fold 0 como teste):
1) impacto por ômica: fração da variância a priori de cada ômica-alvo removida ao observar cada outra ômica
   (sozinha e junto com as demais), calculada pela variância a posteriori exata da análise de Kalman;
2) sensores: features observadas que mais reduzem a incerteza da ômica-alvo (redução individual de traço);
3) desenho de painel: seleção gulosa de features (todas as ômicas) que mais reduzem o traço da covariância
   a posteriori; curva de R² no teste x tamanho do painel, contra painéis aleatórios e de maior variância.
    FILTRO=1 python3 interpreta.py CPTAC_BRCA
Saída: modelo_arvore/interpretacao/<banco>_*.csv
"""
import os, sys, numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.path.insert(0, "/mnt/project-files/modelo_novo/codigo")
a_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import roda as R, benchmark as B
from moda import MODA
b = a_[0]; OUT = os.path.join(AQUI, "..", "interpretacao"); os.makedirs(OUT, exist_ok=True)
V, clin = R.carrega(b); nomes = list(V); cols = {m: list(V[m].columns) for m in nomes}
N = len(clin); idx = np.random.default_rng(0).permutation(N); te = np.array_split(idx, 5)[0]; tr = np.setdiff1d(idx, te)
Vtr, Vte = {}, {}
for m, v in V.items():
    X = v.values; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8; Vtr[m], Vte[m] = (X[tr] - mu) / sd, (X[te] - mu) / sd
mod = MODA(rs=(3.0, 10.0, 30.0)).fit(Vtr)
L, dg, r = mod.L, mod.dg, mod.r
rv = np.full(mod.D, r) if np.ndim(r) == 0 else r
prior = (L ** 2).sum(1) + dg
# 1) impacto por ômica
lin = []
for alvo in nomes:
    U = mod.fatia[alvo]; outras = [m for m in nomes if m != alvo]
    conj = [[o] for o in outras] + ([outras] if len(outras) > 1 else [])
    for c in conj:
        O = np.concatenate([mod.fatia[m] for m in c])
        _, v = mod._analise(L, dg, O, U, np.zeros((1, len(O))), r, var=True)
        p, _ = mod._analise(L, dg, O, U, np.hstack([Vte[m] for m in c]), r)
        lin.append(dict(alvo=alvo, observadas="+".join(c), reducao_var=float(1 - v.sum() / prior[U].sum()),
                        r2_teste=B.r2(Vte[alvo], p)))
pd.DataFrame(lin).to_csv(os.path.join(OUT, f"{b}_impacto_omica.csv"), index=False)
print(pd.DataFrame(lin).round(3).to_string())
# 2) sensores e 3) painel guloso, com P denso (D x D)
P = L @ L.T; P[np.diag_indices_from(P)] += dg
nomes_f = [f"{m}:{c}" for m in nomes for c in cols[m]]
sens = []
for alvo in nomes:
    U = mod.fatia[alvo]; O = np.concatenate([mod.fatia[m] for m in nomes if m != alvo])
    red = (P[np.ix_(U, O)] ** 2).sum(0) / (np.diag(P)[O] + rv[O])
    ordem = np.argsort(-red)[:30]
    sens += [dict(alvo=alvo, feature=nomes_f[O[j]], reducao_traco=float(red[j]), fracao=float(red[j] / prior[U].sum())) for j in ordem]
pd.DataFrame(sens).to_csv(os.path.join(OUT, f"{b}_sensores.csv"), index=False)
Pa = P.copy(); sel = []; tam = [5, 10, 25, 50, 100, 200]
Xte = np.hstack([Vte[m] for m in nomes])
def r2_painel(S):
    S = np.array(S); U = np.setdiff1d(np.arange(mod.D), S)
    p, _ = mod._analise(L, dg, S, U, Xte[:, S], r); return B.r2(Xte[:, U], p)
curva = []
for k in range(max(tam)):
    sc = (Pa ** 2).sum(0) / (np.diag(Pa) + rv)
    sc[sel] = -np.inf; j = int(np.argmax(sc)); sel.append(j)
    pj = Pa[:, j].copy(); Pa -= np.outer(pj, pj) / (pj[j] + rv[j])
    if k + 1 in tam:
        rng = np.random.default_rng(k)
        ale = np.mean([r2_painel(rng.choice(mod.D, k + 1, replace=False)) for _ in range(5)])
        curva.append(dict(tamanho=k + 1, r2_guloso=r2_painel(sel), r2_aleatorio=ale,
                          por_omica=";".join(f"{m}={sum(1 for s in sel if s in set(mod.fatia[m]))}" for m in nomes)))
        print(curva[-1], flush=True)
pd.DataFrame(curva).to_csv(os.path.join(OUT, f"{b}_painel_curva.csv"), index=False)
pd.DataFrame(dict(ordem=range(1, len(sel) + 1), feature=[nomes_f[j] for j in sel])).to_csv(os.path.join(OUT, f"{b}_painel.csv"), index=False)
