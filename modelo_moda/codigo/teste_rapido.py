import sys, time, os, numpy as np
sys.path.insert(0, "/mnt/project-files/modelo_novo/codigo"); sys.argv=sys.argv[:1]+sys.argv[1:]
os.environ["FILTRO"]="1"
import roda as R, benchmark as B
from arvore import ArvoreLatente
b = sys.argv[1]; kw = eval("dict(" + (sys.argv[2] if len(sys.argv)>2 else "") + ")")
V, clin = R.carrega(b); genes = R.genes_das_visoes(V)
N = len(clin); idx = np.random.default_rng(0).permutation(N); te = np.array_split(idx,5)[0]; tr=np.setdiff1d(idx,te)
Vtr,Vte={},{}
for m,v in V.items():
    X=v.values; mu,sd=X[tr].mean(0),X[tr].std(0)+1e-8; Vtr[m],Vte[m]=(X[tr]-mu)/sd,(X[te]-mu)/sd
t=time.time(); mod=ArvoreLatente(**kw).fit(Vtr,genes); print("fit",round(time.time()-t))
r=[]
for alvo in V:
    p,v=mod.prever_var(alvo,{m:Vte[m] for m in V if m!=alvo}); r.append(B.r2(Vte[alvo],p))
    z=np.abs(Vte[alvo]-p)/np.sqrt(v); print(alvo, round(r[-1],3), "cob90", round((z<1.645).mean(),3))
print("media", round(np.mean(r),3))
