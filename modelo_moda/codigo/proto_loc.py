import sys, os, numpy as np
sys.path.insert(0, "/mnt/project-files/modelo_novo/codigo"); os.environ["FILTRO"]="1"
a_=sys.argv[1:]; sys.argv=sys.argv[:1]
import roda as R, benchmark as B
from scipy.cluster.hierarchy import linkage, cophenet
b=a_[0]; f=int(a_[1])
V, clin = R.carrega(b); nomes=list(V)
N=len(clin); idx=np.random.default_rng(0).permutation(N); te=np.array_split(idx,5)[f]; tr=np.setdiff1d(idx,te)
Vtr,Vte={},{}
for m,v in V.items():
    X=v.values; mu,sd=X[tr].mean(0),X[tr].std(0)+1e-8; Vtr[m],Vte[m]=(X[tr]-mu)/sd,(X[te]-mu)/sd
fat={}; o=0
for m in nomes: fat[m]=np.arange(o,o+Vtr[m].shape[1]); o+=Vtr[m].shape[1]
Xtr=np.hstack([Vtr[m] for m in nomes]); Xte=np.hstack([Vte[m] for m in nomes]); n=Xtr.shape[0]
S=Xtr.T@Xtr/(n-1); D=S.shape[0]
iu=np.triu_indices(D,1)
Zl=linkage(np.clip(1-np.abs(S[iu]),0,None),method="average")
H=np.zeros((D,D)); H[iu]=cophenet(Zl); H=H+H.T
for L in [None,0.1,0.2,0.4]:
    T=np.ones_like(S) if L is None else np.exp(-H/L)
    P=S*T; out=[]
    for alvo in nomes:
        U=fat[alvo]; O=np.concatenate([fat[m] for m in nomes if m!=alvo])
        best=max((B.r2(Xte[:,U], np.linalg.solve(P[np.ix_(O,O)]+r*np.eye(len(O)), Xte[:,O].T).T@P[np.ix_(U,O)].T),r) for r in [0.3,1,3,10])
        out.append(best)
    print(L, [(round(a,3),r) for a,r in out], round(np.mean([a for a,_ in out]),3))
