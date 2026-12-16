"""juntar_resultados_045: junta as tabelas do 045 rodado um modelo por processo (pastas <modelo>_t<tentativa>)."""
import glob
import os
import sys

import pandas as pd

out = sys.argv[1]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 500)
dirs = {}
for d in sorted(glob.glob(f"{out}/*_t[123]")):
    m = os.path.basename(d).rsplit("_t", 1)[0]
    if os.path.exists(f"{d}/D_verificacao_grupos.csv"):
        dirs[m] = d
print("modelos:", dirs)
tabs = {}
for nome in ("A_tamanho_galeria", "A_2x2_frames_galeria", "B_atributos", "C_genero", "D_verificacao_grupos"):
    t = pd.concat([pd.read_csv(f"{d}/{nome}.csv") for d in dirs.values()], ignore_index=True)
    t.to_csv(f"{out}/{nome}.csv", index=False)
    tabs[nome] = t
print("\n=== A. rank-1 x tamanho da galeria (estratos ArcFace)")
print(tabs["A_tamanho_galeria"].round(4).to_string(index=False))
print("\n=== A. frames (024|029|todos) x galeria (hard ArcFace); 024 x v1val deve repetir o 024 (adaface 0,4020) e 029 x v3full o 029 (adaface 0,3402)")
print(tabs["A_2x2_frames_galeria"].round(4).to_string(index=False))
B = tabs["B_atributos"]
print("\n=== B. rank-1 por atributo (r1_geral | r1_hard); kprpe e adaface")
for fat, sub in B[B.modelo.isin(["kprpe", "adaface"])].groupby("fator", sort=False):
    print(f"\n{fat}")
    print(sub.pivot_table(index=["valor"], columns="modelo", values=["n", "r1_geral", "r1_hard"],
                          aggfunc="first").round(4).to_string())
C = tabs["C_genero"]
print("\n=== C. genero MASCULINO-FEMININO")
print(C.round(4).to_string(index=False))
D = tabs["D_verificacao_grupos"]
print("\n=== D. verificacao 1:1 por grupo (FMR alvo 1e-3)")
print(D[D.fmr_alvo == 1e-3].drop(columns=["fmr_alvo"]).round(5).to_string(index=False))
print("\n=== D. FMR alvo 1e-4")
print(D[D.fmr_alvo == 1e-4].drop(columns=["fmr_alvo"]).round(5).to_string(index=False))
