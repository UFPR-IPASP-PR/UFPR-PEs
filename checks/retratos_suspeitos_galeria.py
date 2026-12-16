"""050: retratos da galeria v3full muito parecidos entre PIDs diferentes que NAO sao duplicata no catalogo
(mesmo titulo ou nome+nascimento). Junta duas fontes:
  (a) 046 B9: pares (PID consulta, PID top-1) marcados em >=4 modelos;
  (b) 048: vizinho mais proximo na galeria (retrato x retrato), mutuo nos dois modelos e sim >= --sim-min nos dois.
Para cada par: cosseno dos retratos (AdaFace, KP-RPE), md5 e tamanho dos arquivos, URL_FOTO, nome, UF, municipio,
ano, cargo, genero, raca, n de frames avaliados de cada PID, e uma sugestao de classe:
  mesmo_arquivo (md5 igual) | mesma_url | mesma_foto (cos >= 0,95) | mesmo_nome (provavel mesma pessoa) | revisar.
Monta o mosaico (paginas jpg, pares lado a lado) para revisao manual. Inclui como referencia uma pagina com
duplicatas conhecidas do catalogo.

Le so; escreve na pasta --out (nova).
"""
import argparse
import hashlib
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
from base import load_embeddings  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
GAL_DIR = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/image_gallery"
DEMO = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
B9 = f"{AV}/revisao_046/B9_candidatos_duplicata.csv"
VIZ = f"{AV}/metadados_048/t1/5_vizinho_galeria.csv"
MODELOS = ["adaface", "kprpe"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm(s):
    s = "".join(c for c in unicodedata.normalize("NFD", str(s).upper()) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^A-Z ]", " ", s).split()


def fonte(tam):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, tam)
    try:
        return ImageFont.load_default(size=tam)
    except TypeError:
        return ImageFont.load_default()


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def mosaico(df, arqs, demo, out_prefix, titulo, por_pag=24, cols=4, alt=150):
    F, Fp = fonte(13), fonte(18)
    cel_w, cel_h = 2 * int(alt * 0.8) + 30, alt + 78
    paginas = []
    for p0 in range(0, len(df), por_pag):
        bloco = df.iloc[p0:p0 + por_pag]
        rows = (len(bloco) + cols - 1) // cols
        img = Image.new("RGB", (cols * cel_w, rows * cel_h + 34), "white")
        d = ImageDraw.Draw(img)
        d.text((8, 6), f"{titulo} | pares {p0 + 1}-{p0 + len(bloco)} de {len(df)}", fill="black", font=Fp)
        for k, (_, r) in enumerate(bloco.iterrows()):
            x0, y0 = (k % cols) * cel_w, (k // cols) * cel_h + 34
            for j, pid in enumerate((r.PID_a, r.PID_b)):
                x = x0 + 8 + j * (int(alt * 0.8) + 10)
                try:
                    im = Image.open(arqs[pid]).convert("RGB")
                    im.thumbnail((int(alt * 0.8), alt))
                    img.paste(im, (x, y0 + 4))
                except Exception as e:  # noqa: BLE001
                    d.text((x, y0 + 40), f"erro {type(e).__name__}", fill="red", font=F)
                nome = str(demo.NM_URNA_CANDIDATO.get(pid, "?"))[:20]
                d.text((x, y0 + alt + 8), f"{pid} {demo.SG_UF.get(pid, '')} {demo.ANO_ELEICAO.get(pid, '')}",
                       fill="black", font=F)
                d.text((x, y0 + alt + 24), nome, fill="black", font=F)
            cor = {"mesmo_arquivo": "red", "mesma_url": "red", "mesma_foto": "darkorange",
                   "mesmo_nome": "green"}.get(r.classe, "blue")
            d.text((x0 + 8, y0 + alt + 42), f"#{p0 + k + 1} ada {r.cos_adaface:.3f} kp {r.cos_kprpe:.3f} {r.classe}",
                   fill=cor, font=F)
            d.rectangle([x0 + 2, y0, x0 + cel_w - 4, y0 + cel_h - 4], outline="lightgray")
        f = f"{out_prefix}_{p0 // por_pag + 1:02d}.jpg"
        img.save(f, quality=88)
        paginas.append(f)
    return paginas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim-min", type=float, default=0.60)
    ap.add_argument("--min-modelos", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 500)

    demo = pd.read_csv(DEMO, sep=";", dtype=str).drop_duplicates("PID").set_index("PID")
    q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["PID"])
    nfr = q.PID.astype(str).value_counts()

    # duplicatas conhecidas do catalogo
    dup = set()
    dd = demo.reset_index()
    for k in (dd.NR_TITULO_ELEITORAL_CANDIDATO,
              dd.NM_CANDIDATO.str.strip().str.upper() + "|" + dd.DT_NASCIMENTO.fillna("")):
        for _, v in dd[k.notna()].groupby(k[k.notna()]).PID:
            v = sorted(set(v))
            dup |= {(x, y) for x in v for y in v if x < y}
    log(f"pares duplicados no catalogo: {len(dup)}")

    # (a) 046 B9
    b9 = pd.read_csv(B9, dtype={"PID": str, "PID_top1": str})
    b9 = b9[b9.modelos >= a.min_modelos]
    pa = {tuple(sorted(p)): "046" for p in zip(b9.PID, b9.PID_top1)}
    # (b) 048 vizinho mais proximo
    v = pd.read_csv(VIZ, dtype={"PID": str, "viz_adaface": str, "viz_kprpe": str})
    v = v[v.mutuo_e_concorda & (v.sim_adaface >= a.sim_min) & (v.sim_kprpe >= a.sim_min)]
    for p in zip(v.PID, v.viz_adaface):
        k = tuple(sorted(p))
        pa[k] = "046+048" if pa.get(k) == "046" else pa.get(k, "048")
    log(f"pares: 046 B9 (>= {a.min_modelos} modelos) {len(b9)} | 048 vizinho (sim >= {a.sim_min}) {len(v)} | "
        f"uniao sem ordem {len(pa)}")

    # cosseno dos retratos
    emb = {}
    for m in MODELOS:
        gk, ge, _ = load_embeddings(f"{OUT40}/{m}_gallery.npz")
        emb[m] = (dict(zip(map(str, gk), range(len(gk)))), ge)
    rows = []
    for (x, y), fonte_ in pa.items():
        r = {"PID_a": x, "PID_b": y, "fonte": fonte_, "dup_catalogo": (x, y) in dup}
        for m in MODELOS:
            ix, ge = emb[m]
            r[f"cos_{m}"] = float(ge[ix[x]] @ ge[ix[y]]) if x in ix and y in ix else np.nan
        rows.append(r)
    P = pd.DataFrame(rows)

    # arquivos dos retratos (so os PIDs dos pares)
    pids = set(P.PID_a) | set(P.PID_b)
    ref = sorted(dup)[:: max(1, len(dup) // 24)][:24]
    pids |= {p for par in ref for p in par}
    rx = re.compile(r"^(\d+)")
    arqs = {}
    for f in Path(GAL_DIR).iterdir():
        mm = rx.search(f.name)
        if mm and mm.group(1) in pids:
            arqs[mm.group(1)] = str(f)
    log(f"retratos encontrados: {len(arqs)} de {len(pids)}")
    h = {p: md5(f) for p, f in arqs.items()}
    tam = {}
    for p, f in arqs.items():
        try:
            with Image.open(f) as im:
                tam[p] = f"{im.size[0]}x{im.size[1]}"
        except Exception:  # noqa: BLE001
            tam[p] = "erro"

    for s in ("a", "b"):
        c = P[f"PID_{s}"]
        for f in ("NM_URNA_CANDIDATO", "NM_CANDIDATO", "SG_UF", "NM_UE", "ANO_ELEICAO", "DS_CARGO", "SG_PARTIDO",
                  "DS_GENERO", "DS_COR_RACA", "URL_FOTO"):
            P[f"{f}_{s}"] = demo[f].reindex(c).values
        P[f"frames_{s}"] = nfr.reindex(c).fillna(0).astype(int).values
        P[f"md5_{s}"] = c.map(h)
        P[f"tam_{s}"] = c.map(tam)

    def classe(r):
        if r.dup_catalogo:
            return "dup_catalogo"
        if isinstance(r.md5_a, str) and r.md5_a == r.md5_b:
            return "mesmo_arquivo"
        if isinstance(r.URL_FOTO_a, str) and r.URL_FOTO_a.rstrip("/") == str(r.URL_FOTO_b).rstrip("/"):
            return "mesma_url"
        if min(r.cos_adaface, r.cos_kprpe) >= 0.95:
            return "mesma_foto"
        na, nb = set(norm(r.NM_CANDIDATO_a)), set(norm(r.NM_CANDIDATO_b))
        ua, ub = set(norm(r.NM_URNA_CANDIDATO_a)), set(norm(r.NM_URNA_CANDIDATO_b))
        if len(na & nb) >= 2 or (ua and ua == ub):
            return "mesmo_nome"
        return "revisar"

    P["classe"] = P.apply(classe, axis=1)
    P["com_consultas"] = (P.frames_a > 0) | (P.frames_b > 0)
    P["mesma_ue"] = (P.NM_UE_a == P.NM_UE_b) & (P.SG_UF_a == P.SG_UF_b)
    P = P.sort_values(["cos_adaface"], ascending=False).reset_index(drop=True)
    P.index += 1
    P.to_csv(f"{a.out}/pares_retratos_suspeitos.csv", index_label="n")

    print("\n=== resumo por classe")
    print(P.groupby("classe").agg(pares=("PID_a", "size"), com_consultas=("com_consultas", "sum"),
                                  mesma_ue=("mesma_ue", "sum"), cos_ada_med=("cos_adaface", "median"),
                                  frames=("frames_a", "sum")).to_string())
    print("\npor fonte:", P.fonte.value_counts().to_dict())
    print("PIDs distintos nao duplicata do catalogo:", len(set(P[~P.dup_catalogo].PID_a) | set(P[~P.dup_catalogo].PID_b)),
          "| frames desses PIDs:", int(nfr.reindex(list(set(P[~P.dup_catalogo].PID_a) | set(P[~P.dup_catalogo].PID_b)))
                                        .fillna(0).sum()))
    cols = ["PID_a", "PID_b", "classe", "fonte", "cos_adaface", "cos_kprpe", "NM_URNA_CANDIDATO_a",
            "NM_URNA_CANDIDATO_b", "SG_UF_a", "SG_UF_b", "NM_UE_a", "NM_UE_b", "ANO_ELEICAO_a", "ANO_ELEICAO_b",
            "DS_CARGO_a", "DS_CARGO_b", "frames_a", "frames_b"]
    print("\n=== pares (ordenados por cosseno AdaFace)")
    print(P[cols].round(3).to_string())

    sus = P[~P.dup_catalogo]
    pg = mosaico(sus, arqs, demo, f"{a.out}/mosaico_suspeitos", "retratos suspeitos (nao duplicata do catalogo)")
    R = pd.DataFrame([{"PID_a": x, "PID_b": y, "classe": "dup_catalogo",
                       "cos_adaface": float(emb["adaface"][1][emb["adaface"][0][x]] @ emb["adaface"][1][emb["adaface"][0][y]])
                       if x in emb["adaface"][0] and y in emb["adaface"][0] else np.nan,
                       "cos_kprpe": float(emb["kprpe"][1][emb["kprpe"][0][x]] @ emb["kprpe"][1][emb["kprpe"][0][y]])
                       if x in emb["kprpe"][0] and y in emb["kprpe"][0] else np.nan} for x, y in ref])
    pg += mosaico(R, arqs, demo, f"{a.out}/mosaico_referencia_dup_catalogo", "referencia: duplicatas do catalogo")
    print("\nmosaico:", len(pg), "paginas")
    for f in pg:
        print(" ", f)


if __name__ == "__main__":
    main()
