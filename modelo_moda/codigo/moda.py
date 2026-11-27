"""MODA: assimilação de dados multiômica (Multi-Omic Data Assimilation).

Inspiração: análise por ensemble em meteorologia (EnKF/EnVar). O estado de um paciente é o vetor de todas as
features de todas as ômicas. O "background" (prior) é gaussiano, com covariância híbrida
    P = beta * P_ens + (1 - beta) * P_clim
onde P_ens é a covariância do ensemble (os pacientes de treino) e P_clim é uma covariância "climatológica"
estática de posto baixo mais diagonal. Cada ômica medida num paciente novo é uma observação y = H x + e,
e ~ N(0, r I). A análise (posterior) é a atualização de Kalman exata:
    x_a = P H' (H P H' + R)^-1 y,     P_a = P - P H' (H P H' + R)^-1 H P,
o que imputa qualquer conjunto de ômicas (ou de features) faltantes, com variância calibrada por inflação.
Não há fatores latentes: a estrutura vem da covariância do ensemble e da atualização bayesiana.
Hiperparâmetros (beta, r) escolhidos por validação interna (deixa uma ômica de fora), como na sintonia de
filtros por estatística de inovação; inflação kappa ajustada para cobertura nominal.
"""
import numpy as np


class MODA:
    def __init__(self, K=30, betas=(0.5, 0.8, 1.0), rs=(1.0, 3.0, 10.0), nz=15, folds_int=3, sup_peso=0.0,
                 beta=None, r=None, semente=0, cis=0.0, r_por_omica=False, r_hetero=0.0, balanceado=False):
        self.balanceado = balanceado
        self.r_hetero = r_hetero
        self.r_por_omica = r_por_omica
        self.K, self.betas, self.rs, self.nz, self.folds_int = K, betas, rs, nz, folds_int
        self.sup_peso, self.beta_fixo, self.r_fixo, self.semente = sup_peso, beta, r, semente

    # ----- covariância de background em forma fatorada: P = L L' + diag(dg) -----
    def _background(self, X, beta):
        n, D = X.shape
        K = min(self.K, n - 2)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        lam = s[:K] ** 2 / (n - 1); Wv = Vt[:K].T
        psi = np.maximum(1.0 - (Wv ** 2 * lam).sum(1), 0.05)          # features padronizadas: diag(S) ~ 1
        L = np.hstack([np.sqrt(beta / (n - 1)) * X.T, np.sqrt(1 - beta) * Wv * np.sqrt(lam)]) if beta < 1 else \
            np.sqrt(1.0 / (n - 1)) * X.T
        dg = (1 - beta) * psi
        self._psi = psi
        if self.r_hetero:
            self._hetfac = (psi / psi.mean()) ** self.r_hetero
        return L, dg

    def _analise(self, L, dg, O, U, y, r, var=False):
        if self.r_hetero:
            r = (r[O] if np.ndim(r) else r) * self._hetfac[O]; r = np.concatenate([np.zeros(0), r]); rr = np.zeros(L.shape[0]); rr[O] = r; r = rr
        """Atualização de Kalman com Woodbury. y: N x |O|. Devolve média (N x |U|) e var (|U|)."""
        LO, LU = L[O], L[U]
        a = dg[O] + (r[O] if np.ndim(r) else r)          # diagonal de H P H' + R (r por feature ou escalar)
        LOa = LO / a[:, None]
        M = np.eye(L.shape[1]) + LO.T @ LOa               # (q x q)
        Minv_LOaT = np.linalg.solve(M, LOa.T)             # q x |O|
        # A^-1 y = y/a - LOa M^-1 LOa' y
        Ay = y / a - (y @ LOa) @ Minv_LOaT                # A^-1 y (Woodbury)
        mu = (Ay @ LO) @ LU.T                             # P_UO A^-1 y  (P_UO = LU LO')
        if not var:
            return mu, None
        G = LO.T @ LOa - LO.T @ LOa @ np.linalg.solve(M, LO.T @ LOa)   # LO' A^-1 LO
        vU = (LU ** 2).sum(1) + dg[U] - np.einsum("ij,jk,ik->i", LU, G, LU)
        return mu, np.maximum(vU, 1e-6)

    def _r2(self, Y, P):
        return 1 - ((Y - P) ** 2).sum() / (Y ** 2).sum()

    def fit(self, V, genes=None, info=None):
        self.nomes = list(V); dims = [V[m].shape[1] for m in self.nomes]
        X = np.hstack([V[m] for m in self.nomes]); n = X.shape[0]
        self.fatia = {}; o = 0
        for m, d in zip(self.nomes, dims): self.fatia[m] = np.arange(o, o + d); o += d
        self.Dom = o
        self.sup = {}
        if self.sup_peso and info is not None and info.get("rotulos"):
            for rot, y in info["rotulos"].items():
                y = np.asarray(y, dtype=object); ok = np.array([v == v and v is not None for v in y])
                cl = sorted(set(y[ok].astype(str)))
                Y = np.stack([(y.astype(str) == c) & ok for c in cl], 1).astype(float)
                mu_, sd_ = Y[ok].mean(0), Y[ok].std(0) + 1e-8
                Y = (Y - mu_) / sd_; Y[~ok] = 0
                self.sup[rot] = (cl, mu_, sd_, np.arange(X.shape[1], X.shape[1] + len(cl)))
                X = np.hstack([X, self.sup_peso * Y])
        self.D = X.shape[1]
        # ---- sintonia interna (deixa uma ômica de fora) ----
        if self.beta_fixo is not None:
            self.beta, self.r = self.beta_fixo, self.r_fixo
        else:
            rng = np.random.default_rng(self.semente); idx = rng.permutation(n)
            score = {}
            for te in np.array_split(idx, self.folds_int):
                tr = np.setdiff1d(idx, te)
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
                Xa, Xb = (X[tr] - mu) / sd, (X[te] - mu) / sd
                for beta in self.betas:
                    L, dg = self._background(Xa, beta)
                    for r in self.rs:
                        sc = []
                        for alvo in self.nomes:
                            U = self.fatia[alvo]; O = np.concatenate([self.fatia[m] for m in self.nomes if m != alvo])
                            p, _ = self._analise(L, dg, O, U, Xb[:, O], r)
                            sc.append(self._r2(Xb[:, U], p))
                        score.setdefault((beta, r), []).append(np.mean(sc))
            self.beta, self.r = max(score, key=lambda k: np.mean(score[k]))
            self.score_int = {k: float(np.mean(v)) for k, v in score.items()}
            if self.r_por_omica and len(self.nomes) > 2:
                self.r = self._sintoniza_r_omica(X, idx, self.beta, self.r)
        self.L, self.dg = self._background(X, self.beta)
        # ---- inflação: calibra a variância preditiva (cobertura nominal) nos próprios dados de sintonia ----
        self.kappa = 1.0
        if self.beta_fixo is None:
            rat = []
            for te in np.array_split(idx, self.folds_int):
                tr = np.setdiff1d(idx, te)
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
                Xa, Xb = (X[tr] - mu) / sd, (X[te] - mu) / sd
                L, dg = self._background(Xa, self.beta)
                for alvo in self.nomes:
                    U = self.fatia[alvo]; O = np.concatenate([self.fatia[m] for m in self.nomes if m != alvo])
                    p, v = self._analise(L, dg, O, U, Xb[:, O], self.r, var=True)
                    rat.append(((Xb[:, U] - p) ** 2 / v).ravel())
            self.kappa = float(np.median(np.concatenate(rat)) / 0.4549)
        # ---- representação: análise do estado completo projetada nos eixos principais do background ----
        U_, s_, Vt_ = np.linalg.svd(X[:, :self.Dom], full_matrices=False)
        self.eixos = Vt_[: self.nz].T / s_[: self.nz] * np.sqrt(n - 1)
        self.Ztr = self._estado(X[:, :self.Dom], np.arange(self.Dom)) @ self.eixos
        return self

    def _sintoniza_r_omica(self, X, idx, beta, r0):
        cache = []
        for te in np.array_split(idx, self.folds_int):
            tr = np.setdiff1d(idx, te); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            Xa, Xb = (X[tr] - mu) / sd, (X[te] - mu) / sd
            cache.append((self._background(Xa, beta), Xb))
        def aval(rv):
            sc = []
            for (L, dg), Xb in cache:
                for alvo in self.nomes:
                    U = self.fatia[alvo]; O = np.concatenate([self.fatia[m] for m in self.nomes if m != alvo])
                    sc.append(self._r2(Xb[:, U], self._analise(L, dg, O, U, Xb[:, O], rv)[0]))
            return np.mean(sc)
        mult = {m: 1.0 for m in self.nomes}
        def vet():
            rv = np.full(self.D, r0, float)
            for m in self.nomes: rv[self.fatia[m]] = r0 * mult[m]
            return rv
        best = aval(vet())
        for _ in range(2):
            for m in self.nomes:
                for f in (0.3, 3.0):
                    old = mult[m]; mult[m] = old * f; s_ = aval(vet())
                    if s_ > best + 1e-4: best = s_
                    else: mult[m] = old
        self.mult_r = dict(mult)
        return vet()

    def _estado(self, y, O):
        todos = np.arange(self.Dom)
        mu, _ = self._analise(self.L, self.dg, O, todos, y, self.r)
        return mu

    def _monta(self, obs):
        O = np.concatenate([self.fatia[m] for m in obs]); y = np.hstack([obs[m] for m in obs])
        return O, y

    def posterior_z(self, obs):
        O, y = self._monta(obs)
        return self._estado(y, O) @ self.eixos, None

    def prever_var(self, alvo, obs):
        O, y = self._monta(obs)
        mu, v = self._analise(self.L, self.dg, O, self.fatia[alvo], y, self.r, var=True)
        return mu, (self.kappa * v)[None, :] * np.ones((y.shape[0], 1))

    def prever(self, alvo, obs):
        O, y = self._monta(obs)
        return self._analise(self.L, self.dg, O, self.fatia[alvo], y, self.r)[0]

    def rotulo_direto(self, obs):
        O, y = self._monta(obs); out = {}
        for rot, (cl, mu_, sd_, ii) in self.sup.items():
            p, _ = self._analise(self.L, self.dg, O, ii, y, self.r)
            sc = p / self.sup_peso if self.balanceado else p / self.sup_peso * sd_ + mu_   # balanceado: classes com prior igual
            out[rot] = np.array(cl, dtype=object)[sc.argmax(1)]
        return out
