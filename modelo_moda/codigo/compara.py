"""Tabela comparativa: MODA x CisFA x MOFA+ x ridge (mesmos folds). Uso: python3 compara.py BANCOS... [--modelos ...]"""
import sys, os, glob, pandas as pd, numpy as np
A = "/mnt/project-files/modelo_arvore/resultados_filtro"; C = "/mnt/project-files/modelo_novo/resultados_filtro"
args = sys.argv[1:]; mods = ["MODA_r3", "CisFA_final", "CisFA", "mofaplus_k30", "ridge", "poevae_k15"]
if "--modelos" in args: i = args.index("--modelos"); mods = args[i + 1:]; args = args[:i]
L = []
for b in args:
    for m in mods:
        for d in (A, C):
            f = os.path.join(d, f"{b}__{m}.csv")
            if os.path.exists(f):
                x = pd.read_csv(f); x["banco"] = b; x["modelo"] = m; L.append(x); break
d = pd.concat(L)
def agg(pref):
    s = d[d.metrica.str.startswith(pref)]
    return s.groupby(["banco", "modelo", "metrica"]).valor.mean().groupby(["banco", "modelo"]).mean().unstack()
for pref, nome in [("r2_", "R2 medio"), ("acc_", "acuracia balanceada (rotulos)"), ("cindex_", "C-index"), ("cob90_", "cobertura IC90")]:
    t = agg(pref)
    if t.empty: continue
    t = t[[m for m in mods if m in t.columns]]
    print(f"\n== {nome}"); print(t.round(3).to_string()); print("media", t.mean().round(3).to_dict())
