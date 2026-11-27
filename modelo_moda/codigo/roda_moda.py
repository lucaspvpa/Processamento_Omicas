"""Roda o MODA com o protocolo idêntico ao do CisFA (modelo_novo/codigo/roda.py: mesmas partições, padronização,
métricas e leituras de rótulo/sobrevida). Saída: modelo_arvore/resultados_filtro/<banco>__<modelo>.csv
    FILTRO=1 python3 roda_moda.py OV SKCM --modelos MODA
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI); sys.path.insert(0, "/mnt/project-files/modelo_novo/codigo")
a_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import roda as R
from moda import MODA
R.RES = os.path.join(AQUI, "..", "resultados_filtro" if R.FILTRO else "resultados")
R.registra("MODA", lambda V, g, i: MODA().fit(V, g, i))
R.registra("MODA_b1", lambda V, g, i: MODA(betas=(1.0,)).fit(V, g, i))       # ablação: só ensemble (= ridge bayesiano)
R.registra("MODA_r3", lambda V, g, i: MODA(rs=(3.0, 10.0, 30.0)).fit(V, g, i))
R.registra("MODA2", lambda V, g, i: MODA(K=15, betas=(0.3, 0.5, 0.8, 1.0), rs=(1.0, 3.0, 10.0, 30.0)).fit(V, g, i))
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("bancos", nargs="+"); ap.add_argument("--modelos", nargs="+")
    ap.add_argument("--sobrescreve", action="store_true"); a = ap.parse_args(a_)
    for b in a.bancos: R.roda(b, a.modelos, sobrescreve=a.sobrescreve)
