"""juntar_resultados_046: junta as tabelas do 046 rodado um modelo por processo (pastas <modelo>_t<tentativa>)."""
import glob
import os
import sys

import pandas as pd

out = sys.argv[1]
DEMO = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 500)
dirs = {}
for d in sorted(glob.glob(f"{out}/*_t[123]")):
    m = os.path.basename(d).rsplit("_t", 1)[0]
    if os.path.exists(f"{d}/B4_composicao_galeria.csv"):
        dirs[m] = d
print("modelos:", dirs)
um = next(iter(dirs.values()))
for nome in ("B5_funil_por_grupo", "B6_validacao_por_grupo", "B7_pids_anotacao", "B11_fiqa_por_grupo"):
    pd.read_csv(f"{um}/{nome}.csv").to_csv(f"{out}/{nome}.csv", index=False)
T = {}
for nome in ("B1_rank1_frame_vs_pid", "B2_openset_limiar_global", "B3_estratos_quantil_arcface",
             "B4_composicao_galeria", "B8_sem_mudanca_declaracao", "B9_pares_por_modelo"):
    T[nome] = pd.concat([pd.read_csv(f"{d}/{nome}.csv", dtype={"PID": str, "PID_top1": str})
                         for d in dirs.values() if os.path.exists(f"{d}/{nome}.csv")], ignore_index=True)
    T[nome].to_csv(f"{out}/{nome}.csv", index=False)

G = ["todos", "BRANCA", "PARDA", "PRETA"]
B1 = T["B1_rank1_frame_vs_pid"]
print("\n=== B1. rank-1 por frame x media por PID (estratos ArcFace)")
print(B1[(B1.eixo == "cs") & B1.grupo.isin(G)].pivot_table(
    index=["estrato", "grupo"], columns="modelo", values=["r1_frame", "r1_media_pid"], aggfunc="first").round(4).to_string())
print("\n(estratos CLIB-FIQA tercis)")
print(B1[(B1.eixo == "fq") & B1.grupo.isin(G)].pivot_table(
    index=["estrato", "grupo"], columns="modelo", values=["r1_frame", "r1_media_pid"], aggfunc="first").round(4).to_string())
B3 = T["B3_estratos_quantil_arcface"]
print("\n=== B3. estratos por quantil do glintr100 (rank-1 por frame)")
print(B3[B3.grupo == "todos"].pivot_table(index=["eixo", "estrato"], columns="modelo", values="r1_frame",
                                          aggfunc="first").round(4).to_string())
print("\nhard por grupo")
print(B3[(B3.estrato == "hard") & B3.grupo.isin(G[1:])].pivot_table(
    index=["eixo", "grupo"], columns="modelo", values="r1_frame", aggfunc="first").round(4).to_string())
B2 = T["B2_openset_limiar_global"]
print("\n=== B2. open-set, limiar global: FNIR [IC95 por PID] por grupo, todos os estratos")
v = B2[(B2.estrato_cs == "all") & B2.grupo.isin(G)].copy()
v["fnir_ic"] = v.apply(lambda r: f"{r.fnir:.4f} [{r.fnir_lo:.4f},{r.fnir_hi:.4f}]", axis=1)
v["fpir_ic"] = v.apply(lambda r: f"{r.fpir:.4f} [{r.fpir_lo:.4f},{r.fpir_hi:.4f}]", axis=1)
print(v.pivot_table(index=["fpir_global", "grupo"], columns="modelo", values="fnir_ic", aggfunc="first").to_string())
print("\nFPIR observado por grupo no limiar global")
print(v.pivot_table(index=["fpir_global", "grupo"], columns="modelo", values="fpir_ic", aggfunc="first").to_string())
B4 = T["B4_composicao_galeria"]
print("\n=== B4. grupo do top-1 errado e galeria balanceada")
print(B4.round(4).to_string(index=False))
B8 = T["B8_sem_mudanca_declaracao"]
print(f"\n=== B8. frames removidos por raca/cor divergente: {int(B8.frames_removidos.sum())} (catalogo tem 1 linha por PID)")

B9 = T["B9_pares_por_modelo"]
demo = pd.read_csv(DEMO, sep=";", dtype=str).drop_duplicates("PID").set_index("PID")
if len(B9):
    nm = B9.groupby(["PID", "PID_top1"]).agg(modelos=("modelo", "nunique"), frames_max=("frames", "max"),
                                              frac_max=("frac_frames_pid", "max"),
                                              cos_retratos_med=("cos_retratos", "median"),
                                              dup_catalogo=("dup_catalogo", "max")).reset_index()
    nm = nm.sort_values(["modelos", "frac_max"], ascending=False)
    for c, col in (("PID", "a"), ("PID_top1", "b")):
        for f in ("NM_URNA_CANDIDATO", "SG_UF", "ANO_ELEICAO", "DS_CARGO"):
            nm[f"{f}_{col}"] = demo[f].reindex(nm[c]).values
    nm.to_csv(f"{out}/B9_candidatos_duplicata.csv", index=False)
    print(f"\n=== B9. candidatos a duplicata: {len(nm)} pares | em >=4 modelos {(nm.modelos >= 4).sum()} | "
          f"em todos {(nm.modelos == len(dirs)).sum()} | que sao duplicata no catalogo {int(nm.dup_catalogo.sum())}")
    print(nm[nm.modelos >= 4].head(60).round(3).to_string(index=False))
dups = [pd.read_csv(f"{d}/B9_duplicatas_catalogo.csv", dtype={"PID_a": str, "PID_b": str})
        for d in dirs.values() if os.path.exists(f"{d}/B9_duplicatas_catalogo.csv")]
if dups:
    base = dups[0][[c for c in dups[0].columns if not c.startswith("cos_")]]
    for d in dups:
        for c in [c for c in d.columns if c.startswith("cos_")]:
            base[c] = d[c].values
    base.to_csv(f"{out}/B9_duplicatas_catalogo.csv", index=False)
    print(f"\n=== B9. duplicatas do catalogo (mesmo titulo ou nome+nascimento): {len(base)} pares")
    print(base.round(3).to_string(index=False))
