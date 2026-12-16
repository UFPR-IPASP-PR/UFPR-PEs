"""055: (a) confere se a linha do catalogo de cada PID e a da ultima eleicao de que a pessoa participou (2020, 2022,
2024), usando os arquivos brutos do TSE e o titulo de eleitor como chave; mede quantos PIDs tem raca/cor, genero
ou cargo diferentes na ultima eleicao (resposta ao B8, que o catalogo de 1 linha por PID nao permitia);
(b) lista os PIDs dos pares "frames de colega" do 050 (046 B9 em >=4 modelos, retratos diferentes) com o anotador
designado e se ja foram anotados, para atencao na validacao.

Le so; escreve na pasta --out (nova).
"""
import argparse
import csv
import glob
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter

import pandas as pd

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
CAT = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
TSE = {"2022": "/nobackup3/face_rec_pep/UFPR_PEs/csv/consulta_cand_2022_BRASIL.csv",
       "2024": "/nobackup3/face_rec_pep/UFPR_PEs/csv/consulta_cand_2024_BRASIL.csv"}
ZIP2020 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/tse_2020/consulta_cand_2020.zip"
P050 = "/nobackup1/adsouza/retratos_suspeitos_050/pares_retratos_suspeitos.csv"
FV = "/home/adsouza/pipelineV2/construction/frame_validator"
COLS = ["ANO_ELEICAO", "DT_ELEICAO", "NR_TURNO", "SG_UF", "NM_UE", "DS_CARGO", "SQ_CANDIDATO", "NM_CANDIDATO",
        "NR_TITULO_ELEITORAL_CANDIDATO", "DS_GENERO", "DS_COR_RACA", "DS_SIT_TOT_TURNO", "DS_SITUACAO_CANDIDATURA"]
csv.field_size_limit(sys.maxsize)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def titulo(s):
    t = re.sub(r"\D", "", str(s or "")).zfill(12)
    return t if t.isdigit() and int(t) >= 10 ** 8 else ""


def ler(fh):
    return pd.DataFrame([{c: r.get(c, "") for c in COLS} for r in csv.DictReader(fh, delimiter=";")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)

    partes = []
    for ano, f in TSE.items():
        with open(f, encoding="latin-1", newline="") as fh:
            partes.append(ler(fh))
        log(f"TSE {ano}: {len(partes[-1])} linhas")
    with zipfile.ZipFile(ZIP2020) as z:
        with z.open("consulta_cand_2020_BRASIL.csv") as fh:
            partes.append(ler(io.TextIOWrapper(fh, encoding="latin-1", newline="")))
    log(f"TSE 2020: {len(partes[-1])} linhas")
    T = pd.concat(partes, ignore_index=True)
    T["tit"] = T.NR_TITULO_ELEITORAL_CANDIDATO.map(titulo)
    T = T[T.tit != ""].drop_duplicates("SQ_CANDIDATO", keep="last")
    T["data"] = pd.to_datetime(T.DT_ELEICAO, format="%d/%m/%Y", errors="coerce")
    T["eleito"] = T.DS_SIT_TOT_TURNO.str.upper().str.startswith("ELEITO")
    T = T.sort_values(["tit", "data"])
    ult = T.groupby("tit").tail(1).set_index("tit")
    ult_el = T[T.eleito].groupby("tit").tail(1).set_index("tit")
    anos = T.groupby("tit").ANO_ELEICAO.agg(lambda s: ",".join(sorted(set(s))))
    racas = T.groupby("tit").DS_COR_RACA.agg(lambda s: len(set(s)))
    log(f"candidaturas com titulo valido: {len(T)} | pessoas: {T.tit.nunique()}")

    C = pd.read_csv(CAT, sep=";", dtype=str)
    C["tit"] = C.NR_TITULO_ELEITORAL_CANDIDATO.map(titulo)
    q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["PID"])
    aval = set(q.PID.astype(str))
    C["avaliado"] = C.PID.isin(aval)
    C["anos_tse"] = C.tit.map(anos)
    C["n_racas_tse"] = C.tit.map(racas)
    for pref, U in (("ult", ult), ("ult_eleito", ult_el)):
        for c in ("ANO_ELEICAO", "SQ_CANDIDATO", "DS_CARGO", "DS_COR_RACA", "DS_GENERO", "DS_SIT_TOT_TURNO"):
            C[f"{pref}_{c}"] = C.tit.map(U[c])
    C["achado"] = C.ult_SQ_CANDIDATO.notna()
    C["varias_eleicoes"] = C.anos_tse.fillna("").str.contains(",")
    C["linha_e_ultima"] = C.SQ_CANDIDATO == C.ult_SQ_CANDIDATO
    C["linha_e_ultima_eleito"] = C.SQ_CANDIDATO == C.ult_eleito_SQ_CANDIDATO
    C["raca_difere_ult"] = C.achado & (C.DS_COR_RACA.str.upper() != C.ult_DS_COR_RACA.str.upper())
    C["genero_difere_ult"] = C.achado & (C.DS_GENERO.str.upper() != C.ult_DS_GENERO.str.upper())
    C["raca_mudou_alguma_vez"] = C.n_racas_tse.fillna(1) > 1
    C.drop(columns=["NR_TITULO_ELEITORAL_CANDIDATO", "tit"]).to_csv(f"{a.out}/catalogo_x_ultima_eleicao.csv",
                                                                     index=False, sep=";")

    print("\n=== (a) catalogo x ultima eleicao (titulo de eleitor como chave)")
    for nome, S in (("catalogo", C), ("avaliados", C[C.avaliado])):
        print(f"\n[{nome}] PIDs {len(S)} | achados no TSE {S.achado.sum()} | em mais de uma eleicao "
              f"{S.varias_eleicoes.sum()}")
        print("  anos de candidatura (TSE):", S.anos_tse.value_counts().head(8).to_dict())
        v = S[S.achado]
        print(f"  linha do catalogo = ultima candidatura: {v.linha_e_ultima.sum()} | diferente: {(~v.linha_e_ultima).sum()}")
        print(f"  linha do catalogo = ultima eleicao em que foi eleito: {v.linha_e_ultima_eleito.sum()} | "
              f"diferente: {(~v.linha_e_ultima_eleito).sum()}")
        d = v[~v.linha_e_ultima]
        print("  quando difere, ano do catalogo -> ano da ultima candidatura:",
              Counter(zip(d.ANO_ELEICAO, d.ult_ANO_ELEICAO)).most_common(8))
        print(f"  raca/cor do catalogo != da ultima candidatura: {v.raca_difere_ult.sum()} | "
              f"genero: {v.genero_difere_ult.sum()} | raca mudou em alguma eleicao: {v.raca_mudou_alguma_vez.sum()}")
        r = v[v.raca_difere_ult]
        if len(r):
            print("  transicoes de raca/cor (catalogo -> ultima):",
                  Counter(zip(r.DS_COR_RACA, r.ult_DS_COR_RACA)).most_common(10))
    if (C.avaliado & C.raca_difere_ult).any():
        fr = q.PID.astype(str).isin(set(C[C.avaliado & C.raca_difere_ult].PID)).mean()
        print(f"\nfracao dos frames avaliados de PIDs cuja raca/cor muda na ultima eleicao: {fr:.4f}")

    # ---------- (b) pares "frames de colega" do 050
    print("\n=== (b) pares com frames de colega (050), para a validacao")
    P = pd.read_csv(P050, dtype=str)
    P = P[P.fonte.str.contains("046") & (P.dup_catalogo != "True") & (P.cos_adaface.astype(float) < 0.5)]
    asg = json.load(open(f"{FV}/assignments.json"))["assignments"]
    dono = {pid: an for an, pids in asg.items() for pid in pids}
    feitos = {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(f"{FV}/annotations/*.json")}
    rows = []
    for _, r in P.iterrows():
        for pid, outro in ((r.PID_a, r.PID_b), (r.PID_b, r.PID_a)):
            rows.append({"PID": pid, "PID_colega": outro, "municipio": r.NM_UE_a if pid == r.PID_a else r.NM_UE_b,
                         "UF": r.SG_UF_a if pid == r.PID_a else r.SG_UF_b, "mesma_ue": r.mesma_ue,
                         "frames": r.frames_a if pid == r.PID_a else r.frames_b,
                         "anotador": dono.get(pid, ""), "ja_anotado": pid in feitos})
    L = pd.DataFrame(rows)
    L = L[L.frames.astype(int) > 0].drop_duplicates(["PID", "PID_colega"])
    L.to_csv(f"{a.out}/pids_frames_de_colega.csv", index=False)
    print(f"pares {len(P)} | PIDs com frames avaliados {L.PID.nunique()} | ja anotados {L[L.ja_anotado].PID.nunique()} "
          f"| sem anotador designado {L[L.anotador == ''].PID.nunique()}")
    print("por anotador (PIDs ainda nao anotados):",
          L[~L.ja_anotado].groupby("anotador").PID.nunique().sort_values(ascending=False).to_dict())


if __name__ == "__main__":
    main()
