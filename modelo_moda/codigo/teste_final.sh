# TESTE CONGELADO MODA (config MODA_r3 escolhida no dev em Fri Nov 27 07:10:05 UTC 2026)
cd /mnt/project-files/modelo_arvore/codigo; FILTRO=1 OMP_NUM_THREADS=2 python3 roda_moda.py BRCA HNSC LGG LUAD LUSC BLCA STAD LIHC KIRC COAD SARC CPTAC_BRAIN CPTAC_PAAD CPTAC_LUSC CPTAC_COAD --modelos MODA_r3
