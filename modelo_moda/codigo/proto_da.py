import sys, time, os, numpy as np
sys.path.insert(0, "/mnt/project-files/modelo_novo/codigo"); os.environ["FILTRO"]="1"
a_=sys.argv[1:]; sys.argv=sys.argv[:1]
import roda as R, benchmark as B
b=a_[0]; f=int(a_[1]) if len(a_)>1 else 0
V, clin = R.carrega(b); genes = R.genes_das_visoes(V); nomes=list(V)
N=len(clin); idx=np.random.default_rng(0).permutation(N); te=np.array_split(idx,5)[f]; tr=np.setdiff1d(idx,te)
Vtr,Vte={},{}
for m,v in V.items():
    X=v.values; mu,sd=X[tr].mean(0),X[tr].std(0)+1e-8; Vtr[m],Vte[m]=(X[tr]-mu)/sd,(X[te]-mu)/sd
# cis matrix G (same gene across omics)
gl=[]; vis=[]
for i,m in enumerate(nomes):
    for g in genes.get(m,[None]*Vtr[m].shape[1]):
        gl.append(set() if g is None else ({g} if isinstance(g,str) else {x for x in g if isinstance(x,str)})); vis.append(i)
vis=np.array(vis); D=len(gl)
from collections import defaultdict
g2i=defaultdict(list)
for i,gs in enumerate(gl):
    for g in gs: g2i[g].append(i)
G=np.zeros((D,D),np.float32)
for g,ii in g2i.items():
    if len(ii)<=50: G[np.ix_(ii,ii)]=1
np.fill_diagonal(G,0); G[vis[:,None]==vis[None,:]]=0
print("pares cis", int(G.sum()/2))
fat={}; o=0
for m in nomes: fat[m]=np.arange(o,o+Vtr[m].shape[1]); o+=Vtr[m].shape[1]
def prev(Xtr, Xo_te, O, U, r, c, rho):
    n=Xtr.shape[0]; S=Xtr.T@Xtr/(n-1)
    SO=S[np.ix_(O,O)].copy(); same=vis[O][:,None]==vis[O][None,:]
    POO=np.where(same, rho*SO, SO)+c*(G[np.ix_(O,O)]*SO)
    PUO=S[np.ix_(U,O)]+c*(G[np.ix_(U,O)]*S[np.ix_(U,O)])
    A=POO+r*np.eye(len(O))
    return np.linalg.solve(A, Xo_te.T).T@PUO.T
Xtr=np.hstack([Vtr[m] for m in nomes]); Xte=np.hstack([Vte[m] for m in nomes])
res={}
for alvo in nomes:
    U=fat[alvo]; O=np.concatenate([fat[m] for m in nomes if m!=alvo])
    for r in [0.3,1,3]:
        for c in [0,1]:
            for rho in [0.5,0.75,1]:
                p=prev(Xtr, Xte[:,O], O, U, r, c, rho); res.setdefault((r,c,rho),[]).append(B.r2(Xte[:,U],p))
for k,v in sorted(res.items(), key=lambda kv:-np.mean(kv[1]))[:8]: print(k, np.round(v,3), round(np.mean(v),3))
