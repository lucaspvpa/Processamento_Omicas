# TESTE SUPERVISIONADO CONGELADO: MODA_DAb_p1 escolhido no dev (6 bancos + rótulos extras PAAD/SKCM)
cd /mnt/project-files/modelo_arvore/codigo
printf "%s\n" BRCA LGG STAD LUAD BLCA SARC KIRC HNSC LIHC LUSC COAD | xargs -P 2 -I{} sh -c "FILTRO=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 roda_sup_moda.py {} --modelos MODA_DAb_p1 >> ../logs/sup_teste_{}.log 2>&1"
echo FIM > ../logs/FIM_SUP_TESTE
