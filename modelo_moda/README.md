# MODA: assimilação de dados multiômica (e a árvore latente descartada)

Modelo novo, sem fatores latentes: análise bayesiana de Kalman (EnKF/EnVar da meteorologia) sobre o estado
multiômico completo do paciente. Mesmo protocolo do CisFA (modelo_novo/codigo/roda.py e roda_sup.py, FILTRO=1).

- codigo/moda.py: o modelo (covariância híbrida ensemble + climatológica, análise de Kalman por Woodbury, sintonia
  interna deixando uma ômica de fora, inflação para cobertura, rótulo no estado com decisão balanceada).
- codigo/roda_moda.py: imputação + subtipo/sobrevida (variante final: MODA_r3).
- codigo/roda_sup_moda.py: supervisionado (variante final: MODA_DAb_p1).
- codigo/avalia_intersim_moda.py: InterSIM (ARI e imputação).
- codigo/interpreta.py: impacto por ômica, sensores, painel guloso -> interpretacao/.
- codigo/compara.py, tab_sup.py, estat.py: tabelas e testes de Wilcoxon (teste_tabela.txt, teste_estatisticas.txt).
- codigo/arvore.py: árvore latente gaussiana (descartada no dev, R2 0,09 no OV).
- codigo/proto_*.py: protótipos de diagnóstico (vizinhança, localização, covariância híbrida).
- teste_final.sh e sup_teste.sh: testes congelados (rodados uma vez).
Relatório: Claude Doc "MODA: assimilação de dados multiômica" (https://claude.ai/artifact/NV4ZKSXhzUf3fLUoJXWpka).
