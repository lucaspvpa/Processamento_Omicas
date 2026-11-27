import sys, time, os, numpy as np
sys.path.insert(0, "/mnt/project-files/modelo_novo/codigo"); os.environ["FILTRO"]="1"
a_=sys.argv[1:]; sys.argv=sys.argv[:1]
import roda as R, benchmark as B
from moda import MODA
b=a_[0]; f=int(a_[1]); kw=eval("dict("+(a_[2] if len(a_)>2 else "")+")")
V, clin = R.carrega(b); nomes=list(V)
N=len(clin); idx=np.random.default_rng(0).permutation(N); te=np.array_split(idx,5)[f]; tr=np.setdiff1d(idx,te)
Vtr,Vte={},{}
for m,v in V.items():
    X=v.values; mu,sd=X[tr].mean(0),X[tr].std(0)+1e-8; Vtr[m],Vte[m]=(X[tr]-mu)/sd,(X[te]-mu)/sd
t=time.time(); mod=MODA(**kw).fit(Vtr); print("fit",round(time.time()-t),"beta",mod.beta,"r",mod.r,"kappa",round(mod.kappa,2))
r=[]
for alvo in nomes:
    p,v=mod.prever_var(alvo,{m:Vte[m] for m in nomes if m!=alvo}); r.append(B.r2(Vte[alvo],p))
    z=np.abs(Vte[alvo]-p)/np.sqrt(v); print(alvo, round(r[-1],3),"cob90",round((z<1.645).mean(),3))
print("media",round(np.mean(r),3))
