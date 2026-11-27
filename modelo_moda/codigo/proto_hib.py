import sys, os, numpy as np
sys.path.insert(0, "/mnt/project-files/modelo_novo/codigo"); os.environ["FILTRO"]="1"
a_=sys.argv[1:]; sys.argv=sys.argv[:1]
import roda as R, benchmark as B
b=a_[0]; f=int(a_[1])
V, clin = R.carrega(b); nomes=list(V)
N=len(clin); idx=np.random.default_rng(0).permutation(N); te=np.array_split(idx,5)[f]; tr=np.setdiff1d(idx,te)
Vtr,Vte={},{}
for m,v in V.items():
    X=v.values; mu,sd=X[tr].mean(0),X[tr].std(0)+1e-8; Vtr[m],Vte[m]=(X[tr]-mu)/sd,(X[te]-mu)/sd
fat={}; o=0
for m in nomes: fat[m]=np.arange(o,o+Vtr[m].shape[1]); o+=Vtr[m].shape[1]
Xtr=np.hstack([Vtr[m] for m in nomes]); Xte=np.hstack([Vte[m] for m in nomes]); n=Xtr.shape[0]
S=Xtr.T@Xtr/(n-1)
ev,evec=np.linalg.eigh(S)
for K in [15,30]:
    lam=ev[::-1][:K]; Wv=evec[:,::-1][:,:K]
    s2=np.maximum(np.diag(S)-(Wv**2*lam).sum(1),0.05)
    Bs=(Wv*lam)@Wv.T+np.diag(s2)
    for beta in [0,0.5,0.8,1.0]:
        P=beta*S+(1-beta)*Bs; res=[]
        for r in [0.3,1,3]:
            out=[]
            for alvo in nomes:
                U=fat[alvo]; O=np.concatenate([fat[m] for m in nomes if m!=alvo])
                out.append(B.r2(Xte[:,U], np.linalg.solve(P[np.ix_(O,O)]+r*np.eye(len(O)), Xte[:,O].T).T@P[np.ix_(U,O)].T))
            res.append((round(np.mean(out),3),r))
        print(K,beta,res)
