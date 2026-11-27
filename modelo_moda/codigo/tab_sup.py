import pandas as pd,glob,sys
bancos=sys.argv[1].split(","); mods=sys.argv[2].split(",")
L=[pd.read_csv(f) for d in ["/mnt/project-files/modelo_arvore/resultados_sup_filtro","/mnt/project-files/modelo_novo/resultados_sup_filtro"] for f in glob.glob(d+"/*.csv")]
d=pd.concat([x for x in L if len(x)]); d=d[d.banco.isin(bancos)&d.modelo.isin(mods)]
d["cen"]=d.cenario.where(d.cenario=="todas","falta1")
t=d.groupby(["cen","banco","rotulo","modelo"]).valor.mean().unstack()[mods]
print(t.round(3).to_string()); print(t.groupby(level=0).mean().round(3).to_string())
for c in ["todas","falta1"]:
    tt=t.loc[c]; print(c,"vitorias vs DIABLO", {m:int((tt[m]>tt["DIABLO"]).sum()) for m in mods if m!="DIABLO"}, "de", len(tt))
