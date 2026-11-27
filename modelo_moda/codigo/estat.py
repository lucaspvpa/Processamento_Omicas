import pandas as pd, numpy as np, glob, os
from scipy.stats import wilcoxon
T="BLCA BRCA COAD HNSC KIRC LGG LIHC LUAD LUSC SARC STAD CPTAC_BRAIN CPTAC_COAD CPTAC_LUSC CPTAC_PAAD".split()
def le(b,m):
    for d in ("/mnt/project-files/modelo_arvore/resultados_filtro","/mnt/project-files/modelo_novo/resultados_filtro"):
        f=f"{d}/{b}__{m}.csv"
        if os.path.exists(f): return pd.read_csv(f)
def r2(b,m):
    x=le(b,m); x=x[x.metrica.str.startswith("r2_")]; return x.groupby("metrica").valor.mean().mean()
out=[]
R={m:np.array([r2(b,m) for b in T]) for m in ["MODA_r3","CisFA_final","mofaplus_k30","ridge"]}
print(pd.DataFrame(R,index=T).round(3).to_string())
for m in ["CisFA_final","mofaplus_k30","ridge"]:
    d=R["MODA_r3"]-R[m]; print(f"imputacao MODA - {m}: {d.mean():+.3f}, vence {int((d>0).sum())}/15, p={wilcoxon(d).pvalue:.2g}")
# rótulos+C-index por métrica
def met(b,m,pref):
    x=le(b,m); x=x[x.metrica.str.startswith(pref)]; return x.groupby("metrica").valor.mean()
for pref in ["acc_","cindex_"]:
    a=pd.concat([met(b,"MODA_r3",pref) for b in T]); 
    for m in ["CisFA_final","mofaplus_k30"]:
        c=pd.concat([met(b,m,pref) for b in T]); d=(a.values-c.values); d=d[~np.isnan(d)]
        print(f"{pref} MODA - {m}: {d.mean():+.3f} vence {int((d>0).sum())}/{len(d)} p={wilcoxon(d).pvalue:.2g}")
L=[pd.read_csv(f) for d in ["/mnt/project-files/modelo_arvore/resultados_sup_filtro","/mnt/project-files/modelo_novo/resultados_sup_filtro"] for f in glob.glob(d+"/*.csv")]
s=pd.concat([x for x in L if len(x)]); s=s[s.banco.isin(T)]; s["cen"]=s.cenario.where(s.cenario=="todas","falta1")
t=s.groupby(["cen","banco","rotulo","modelo"]).valor.mean().unstack()
print(t.loc["todas"][["MODA_DAb_p1","DIABLO","CisFA_DA_p10"]].round(3).to_string())
for c in ["todas","falta1"]:
    for m in ["DIABLO","CisFA_DA_p10"]:
        d=(t.loc[c]["MODA_DAb_p1"]-t.loc[c][m]).dropna(); print(f"sup {c} MODA_DA - {m}: {d.mean():+.3f} vence {int((d>0).sum())}/{len(d)} p={wilcoxon(d).pvalue:.2g}")
