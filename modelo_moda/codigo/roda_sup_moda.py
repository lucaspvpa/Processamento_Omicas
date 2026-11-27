"""Supervisionado do MODA com o protocolo de modelo_novo/codigo/roda_sup.py (mesmos folds, cenários todas/sem_X,
acurácia balanceada). O rótulo entra como parte do estado (indicadoras) e é assimilado/previsto pela análise de Kalman.
    FILTRO=1 python3 roda_sup_moda.py BRCA_mixomics GBM --modelos MODA_DA_p1
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI); sys.path.insert(0, "/mnt/project-files/modelo_novo/codigo")
a_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import roda_moda  # noqa registra MODA no roda
import roda as R, roda_sup as S
from moda import MODA
S.RES = os.path.join(AQUI, "..", "resultados_sup_extra" if os.environ.get("SUPEXTRA") else ("resultados_sup_filtro" if R.FILTRO else "resultados_sup"))
os.makedirs(S.RES, exist_ok=True)
for p in (0.3, 1, 3, 10):
    R.registra(f"MODA_DA_p{p}", lambda V, g, i, p=p: MODA(rs=(3.0, 10.0, 30.0), sup_peso=p).fit(V, g, i))
for p in (1, 3):
    R.registra(f"MODA_DAb_p{p}", lambda V, g, i, p=p: MODA(rs=(3.0, 10.0, 30.0), sup_peso=p, balanceado=True).fit(V, g, i))
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("bancos", nargs="+"); ap.add_argument("--modelos", nargs="+"); a = ap.parse_args(a_)
    for b in a.bancos: S.roda(b, a.modelos)
