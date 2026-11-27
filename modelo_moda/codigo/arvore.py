"""Árvore latente gaussiana multiômica (MOLT: Multi-Omic Latent Tree).

Folhas = features de todas as ômicas (CNV, metilação, RNA, proteína...). Nós internos = variáveis latentes
("programas") organizadas numa árvore binária: cada nó v tem um pai p e v = a_v p + e_v, e_v ~ N(0, s_v).
A estrutura é aprendida dos dados (aglomeração por |correlação|, com prior cis: features do mesmo gene em ômicas
diferentes se unem primeiro). Parâmetros por EM (MAP) com propagação de crenças gaussiana exata (O(D N) por passo).
Imputação de qualquer conjunto de ômicas faltantes = média a posteriori exata das folhas não observadas.
"""
import numpy as np
from scipy.cluster.hierarchy import linkage


class ArvoreLatente:
    def __init__(self, cis=True, bonus_cis=0.5, it=30, c_piso=0.05, ligacao="average", lam=1.0, nz=15,
                 sup_peso=0, metodo_z="score", semente=0, rotulos=None, gama=1.0):
        self.gama = gama
        self.cis, self.bonus_cis, self.it, self.c_piso, self.ligacao = cis, bonus_cis, it, c_piso, ligacao
        self.lam, self.nz, self.sup_peso, self.metodo_z = lam, nz, sup_peso, metodo_z

    # ---------------- estrutura ----------------
    def _estrutura(self, X, genes_f):
        D = X.shape[1]
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
        C = np.abs(Xs.T @ Xs / X.shape[0])
        if self.gama != 1.0:
            mesma = self.vista[:, None] == self.vista[None, :]
            C = np.where(mesma, C * self.gama, C); del mesma
        dist = 1.0 - C
        if self.cis and genes_f is not None:
            from collections import defaultdict
            g2i = defaultdict(list)
            for i, gs in enumerate(genes_f):
                for g in gs:
                    g2i[g].append(i)
            for g, ii in g2i.items():
                if len(ii) < 2 or len(ii) > 50: continue
                ii = np.array(ii); vis = self.vista[ii]
                for a in range(len(ii)):
                    for b in range(a + 1, len(ii)):
                        if vis[a] != vis[b]:
                            dist[ii[a], ii[b]] *= self.bonus_cis; dist[ii[b], ii[a]] *= self.bonus_cis
        np.fill_diagonal(dist, 0)
        iu = np.triu_indices(D, 1)
        Z = linkage(np.clip(dist[iu], 0, None), method=self.ligacao)
        del dist, C
        n = 2 * D - 1
        filhos = np.zeros((D - 1, 2), int); pai = -np.ones(n, int)
        for k in range(D - 1):
            a, b = int(Z[k, 0]), int(Z[k, 1]); filhos[k] = (a, b); pai[a] = pai[b] = D + k
        self.D, self.n, self.filhos, self.pai, self.altura = D, n, filhos, pai, Z[:, 2]
        # inicialização: latente = média alinhada em sinal das folhas (recursiva), arestas por regressão
        N = X.shape[0]
        U = np.zeros((n, N)); U[:D] = Xs.T
        tam = np.ones(n)
        for k in range(D - 1):
            a, b = filhos[k]
            sg = np.sign((U[a] * U[b]).mean()) or 1.0
            u = tam[a] * U[a] + sg * tam[b] * U[b]
            U[D + k] = (u - u.mean()) / (u.std() + 1e-8); tam[D + k] = tam[a] + tam[b]
        self.tam = tam
        self.a = np.zeros(n); self.s = np.ones(n)
        for v in range(n - 1):
            p = pai[v]; r = (U[v] * U[p]).mean()
            self.a[v] = r; self.s[v] = max(1 - r * r, self.c_piso if v < D else 1e-3)
        self.var0 = 1.0

    # ---------------- propagação de crenças ----------------
    def _bp(self, X, obs_mask, estat=False):
        """X: N x D (valores nas folhas observadas), obs_mask: D bool. Devolve médias e variâncias a posteriori."""
        D, n, a, s = self.D, self.n, self.a, self.s
        N = X.shape[0]
        Jup = np.zeros(n); hup = np.zeros((n, N))
        o = obs_mask
        Jup[:D][o] = a[:D][o] ** 2 / s[:D][o]
        hup[:D][o] = (a[:D][o] / s[:D][o])[:, None] * X[:, o].T
        Jb = np.zeros(n); hb = np.zeros((n, N))
        for k in range(D - 1):
            v = D + k; c1, c2 = self.filhos[k]
            Jb[v] = Jup[c1] + Jup[c2]; hb[v] = hup[c1] + hup[c2]
            if v < n - 1:
                den = 1 + s[v] * Jb[v]
                Jup[v] = a[v] ** 2 * Jb[v] / den; hup[v] = a[v] * hb[v] / den
        Jp = np.zeros(n); mu = np.zeros((n, N))
        r = n - 1
        Jp[r] = 1 / self.var0 + Jb[r]; mu[r] = hb[r] / Jp[r]
        if estat:
            S = dict(Evc=np.zeros(n), Ev2=np.zeros(n), Ec2=np.zeros(n))
        for k in range(D - 2, -1, -1):
            v = D + k
            Jv, hv = Jp[v], mu[v] * Jp[v]
            for c in self.filhos[k]:
                Je, he = Jv - Jup[c], hv - hup[c]
                ac, sc = a[c], s[c]
                if c < D and o[c]:
                    # folha observada: E[c]=x
                    x = X[:, c]
                    # v | resto, c: precisão Je + a^2/s, h = he + a x / s
                    Jvc = Je + ac * ac / sc
                    m_v = (he + ac * x / sc) / Jvc
                    mu[c] = x; Jp[c] = np.inf
                    if estat:
                        S["Evc"][c] = (m_v * x).sum(); S["Ev2"][c] = (m_v ** 2).sum() + N / Jvc; S["Ec2"][c] = (x * x).sum()
                    continue
                jb, hbc = (Jb[c], hb[c]) if c >= D else (0.0, 0.0)
                A11, A12, A22 = Je + ac * ac / sc, -ac / sc, 1 / sc + jb
                det = A11 * A22 - A12 * A12
                C11, C12, C22 = A22 / det, -A12 / det, A11 / det
                mv = C11 * he + C12 * hbc; mc = C12 * he + C22 * hbc
                mu[c] = mc; Jp[c] = 1 / C22
                if estat:
                    S["Evc"][c] = (mv * mc).sum() + N * C12; S["Ev2"][c] = (mv ** 2).sum() + N * C11
                    S["Ec2"][c] = (mc ** 2).sum() + N * C22
        var = np.where(np.isinf(Jp), 0.0, 1 / np.where(Jp == 0, 1, Jp))
        if estat:
            S["Er2"] = (mu[r] ** 2).sum() + N / Jp[r]
            return mu, var, S
        return mu, var

    def _passo_m(self, S, N):
        D, n = self.D, self.n
        lam = self.lam
        for c in range(n - 1):
            a = S["Evc"][c] / (S["Ev2"][c] + lam)
            s = (S["Ec2"][c] - 2 * a * S["Evc"][c] + a * a * S["Ev2"][c] + 2 * 0.01) / (N + 2 * 1.0)
            self.a[c] = a; self.s[c] = max(s, self.c_piso if c < D else 1e-4)
        self.var0 = S["Er2"] / N

    def _normaliza(self, mu, var):
        """Fixa a escala das latentes (segundo momento médio = 1) sem mudar a distribuição das folhas."""
        D, n = self.D, self.n
        m2 = (mu[D:] ** 2).mean(1) + var[D:]
        f = 1 / np.sqrt(np.maximum(m2, 1e-12))       # v' = f v
        fv = np.ones(n); fv[D:] = f
        for c in range(n - 1):
            p = self.pai[c]
            self.a[c] *= fv[c] / fv[p]; self.s[c] *= fv[c] ** 2
        self.var0 *= fv[n - 1] ** 2

    # ---------------- API ----------------
    def fit(self, V, genes=None, info=None):
        self.nomes = list(V); self.dim = {m: V[m].shape[1] for m in self.nomes}
        X = np.hstack([V[m] for m in self.nomes]); N = X.shape[0]
        self.vista = np.concatenate([[i] * self.dim[m] for i, m in enumerate(self.nomes)])
        self.fatia = {}; o = 0
        for m in self.nomes: self.fatia[m] = slice(o, o + self.dim[m]); o += self.dim[m]
        genes_f = None
        if genes is not None:
            genes_f = []
            for m in self.nomes:
                for g in genes.get(m, [None] * self.dim[m]):
                    genes_f.append([] if g is None else ([g] if isinstance(g, str) else [x for x in g if isinstance(x, str)]))
        # supervisão: rótulos como folhas extras (indicadoras padronizadas, repetidas sup_peso vezes)
        self.sup = {}
        if self.sup_peso and info is not None and info.get("rotulos"):
            for rot, y in info["rotulos"].items():
                ok = np.array([v == v and v is not None for v in y])
                cl = sorted(set(np.asarray(y)[ok].astype(str)))
                Y = np.zeros((N, len(cl)))
                for j, c in enumerate(cl): Y[:, j] = (np.asarray(y).astype(str) == c) & ok
                mu_, sd_ = Y[ok].mean(0), Y[ok].std(0) + 1e-8
                Y = (Y - mu_) / sd_; Y[~ok] = 0
                Y = np.repeat(Y, self.sup_peso, axis=1)
                self.sup[rot] = (cl, mu_, sd_, X.shape[1], len(cl))
                X = np.hstack([X, Y]); self.vista = np.concatenate([self.vista, [len(self.nomes)] * Y.shape[1]])
                genes_f = (genes_f or [[] for _ in range(X.shape[1] - Y.shape[1])]) + [[] for _ in range(Y.shape[1])]
        self.Dtot = X.shape[1]
        self._estrutura(X, genes_f)
        obs = np.ones(self.D, bool)
        for _ in range(self.it):
            mu, var, S = self._bp(X, obs, estat=True)
            self._passo_m(S, N)
            mu, var = self._bp(X, obs)
            self._normaliza(mu, var)
        mu, var = self._bp(X, obs)
        self._escolhe_z(mu)
        self.Ztr = mu[self.zsel].T
        return self

    def _escolhe_z(self, mu):
        D, n = self.D, self.n
        # correlação folha-latente ao longo do caminho; score = soma de corr^2 das folhas do subárvore
        sd = np.sqrt(mu.var(1) + 1e-12)
        sc = np.zeros(n)
        # corr(c, pai) aproximada pelos parâmetros: a * sd_pai / sd_c (latentes têm 2º momento 1)
        Dv = self.Dtot if not self.sup else min(v[3] for v in self.sup.values())
        for leaf in range(Dv):
            r = 1.0; v = leaf
            while self.pai[v] >= 0:
                p = self.pai[v]
                r *= abs(self.a[v]) * 1.0 / np.sqrt(self.a[v] ** 2 + self.s[v]) if v >= D or True else 1
                sc[p] += r * r; v = p
        if self.metodo_z == "corte":
            from scipy.cluster.hierarchy import fcluster
            sel = []
            fr = [n - 1]
            while len(fr) < self.nz:
                big = max(fr, key=lambda v: self.tam[v] if v >= D else -1)
                if big < D: break
                fr.remove(big); fr += list(self.filhos[big - D])
            sel = [v for v in fr if v >= D]
        else:
            sel = list(np.argsort(-sc)[: self.nz])
        self.score = sc; self.zsel = np.array(sel)

    def _monta(self, obs):
        N = next(iter(obs.values())).shape[0]
        X = np.zeros((N, self.D)); m = np.zeros(self.D, bool)
        for k, v in obs.items():
            X[:, self.fatia[k]] = v; m[self.fatia[k]] = True
        return X, m

    def posterior_z(self, obs):
        X, m = self._monta(obs); mu, var = self._bp(X, m)
        return mu[self.zsel].T, var[self.zsel]

    def prever_var(self, alvo, obs):
        X, m = self._monta(obs); mu, var = self._bp(X, m)
        sl = self.fatia[alvo]
        return mu[sl].T, var[sl][None, :] * np.ones((X.shape[0], 1))

    def prever(self, alvo, obs):
        return self.prever_var(alvo, obs)[0]

    def rotulo_direto(self, obs):
        X, m = self._monta(obs); mu, _ = self._bp(X, m); out = {}
        for rot, (cl, mu_, sd_, ini, k) in self.sup.items():
            P = mu[ini: ini + k * self.sup_peso].T.reshape(X.shape[0], k, self.sup_peso).mean(2) * sd_ + mu_
            out[rot] = np.array(cl, dtype=object)[P.argmax(1)]
        return out
