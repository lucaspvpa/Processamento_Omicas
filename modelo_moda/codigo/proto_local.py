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
Xtr=np.hstack([Vtr[m] for m in nomes]); Xte=np.hstack([Vte[m] for m in nomes])
def ridge(XO,XU,xo,r):
    n=XO.shape[0]; return xo@np.linalg.solve(XO.T@XO/(n-1)+r*np.eye(XO.shape[1]), XO.T@XU/(n-1))
for alvo in nomes:
    U=fat[alvo]; O=np.concatenate([fat[m] for m in nomes if m!=alvo])
    XO,XU=Xtr[:,O],Xtr[:,U]; xo=Xte[:,O]
    out=[]
    for r in [3]:
        out.append(("ridge",B.r2(Xte[:,U],ridge(XO,XU,xo,r))))
        # local mean via kernel on observed omics (PCA space), within-neighborhood residual regression
        from sklearn.decomposition import PCA
        pc=PCA(20).fit(XO); Ztr=pc.transform(XO); Zte=pc.transform(xo)
        for k in [10,30]:
            from sklearn.neighbors import NearestNeighbors
            nn=NearestNeighbors(n_neighbors=k+1).fit(Ztr)
            # training local means (leave-self-out)
            _,ii=nn.kneighbors(Ztr); ii=ii[:,1:]
            MO=XO[ii].mean(1); MU=XU[ii].mean(1)
            _,jj=nn.kneighbors(Zte,n_neighbors=k)
            mo=XO[jj].mean(1); mu_=XU[jj].mean(1)
            for lam in [0.25,0.5,1.0]:
                # shrink local mean toward global (0) by lam
                RO=XO-lam*MO; RU=XU-lam*MU
                p=lam*mu_+ridge(RO,RU,xo-lam*mo,r)
                out.append((f"local k{k} l{lam}",B.r2(Xte[:,U],p)))
    print(alvo, [(a,round(v,3)) for a,v in out])
