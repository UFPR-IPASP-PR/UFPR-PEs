"""042: confere o data/fontes.tsv do 039 linha a linha contra uma reconstrucao a partir do queries.parquet,
procura a origem do byte trocado (deteccao.jsonl do 026 / queries.parquet / so o fontes.tsv), confere as chaves das
partes de embedding ja gravadas pelo 040 e, se as unicas diferencas forem no fontes.tsv, grava a versao corrigida
(fontes.tsv.tmp -> os.replace; a original fica como fontes.tsv.042bak via hardlink antes da troca)."""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from insightface.utils import face_align

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
ANOT = "/nobackup1/adsouza/v2_anotacoes"
DATA = f"{AV}/data"
LM_COLS = [f"lm{k}_{a}" for k in range(5) for a in ("x", "y")]
KEY_RE = re.compile(r"^\d+/[A-Za-z0-9_-]{11}/[A-Za-z0-9_.]+\.png$")
SRC_RE = re.compile(r"^(/nobackup1/adsouza/v2_anotacoes/crops/\d+/[A-Za-z0-9_-]{11}/[A-Za-z0-9_.]+\.png|B:bloco_\d{5}\.npz:\d+)$")
GRAVAR = "--gravar" in sys.argv


def esperado():
    q = pd.read_parquet(f"{DATA}/queries.parquet", columns=["key", "crop_src"] + LM_COLS)
    print(f"queries.parquet: {len(q)} linhas", flush=True)
    lms = q[LM_COLS].to_numpy(np.float32).reshape(-1, 5, 2)
    kps = np.empty_like(lms)
    for i, x in enumerate(lms):
        m = face_align.estimate_norm(x, image_size=112)
        kps[i] = x @ m[:, :2].T + m[:, 2]
    kps = kps.reshape(-1, 10)
    bloco = q["crop_src"].where(q["crop_src"].str.startswith("B:"), "").str.split(":").str[1].fillna("")
    ordem = np.lexsort((bloco.to_numpy(), (bloco != "").to_numpy()))
    linhas = [(q["key"].iat[i] + "\t" + q["crop_src"].iat[i] + "\t" +
               "\t".join(f"{v:.6f}" for v in kps[i]) + "\n").encode() for i in ordem]
    return q, linhas


def main():
    q, novas = esperado()
    print("chaves com formato inesperado no parquet:", int((~q["key"].str.match(KEY_RE)).sum()))
    print("crop_src com formato inesperado no parquet:", int((~q["crop_src"].str.match(SRC_RE)).sum()))
    png = q["crop_src"].str.startswith("/")
    rel = q.loc[png, "crop_src"].str.replace(f"{ANOT}/crops/", "", regex=False)
    print("png cujo caminho nao termina na chave:", int((rel != q.loc[png, "key"]).sum()))

    difs = []
    with open(f"{DATA}/fontes.tsv", "rb") as fh:
        for i, l in enumerate(fh):
            if i >= len(novas) or l != novas[i]:
                difs.append(i)
                if len(difs) <= 10:
                    print(f"  linha {i}\n    arquivo   {l[:160]!r}\n    esperado  {novas[i][:160] if i < len(novas) else None!r}")
    n_arq = i + 1
    print(f"fontes.tsv: {n_arq} linhas | esperado {len(novas)} | linhas diferentes: {len(difs)}", flush=True)
    for i in difs[:10]:
        a = open(f"{DATA}/fontes.tsv", "rb").readlines()[i] if len(difs) <= 3 else b""
        if a and len(a) == len(novas[i]):
            pos = [j for j in range(len(a)) if a[j] != novas[i][j]]
            print(f"  linha {i}: bytes diferentes nas posicoes {pos} -> xor {[hex(a[j] ^ novas[i][j]) for j in pos]}")

    # a chave da linha ruim no deteccao.jsonl do 026 (origem do crop_src)
    if difs:
        chaves = {novas[i].split(b"\t")[0].decode() for i in difs[:10]}
        pares = {"/".join(c.split("/")[:2]).encode() for c in chaves}
        stems = {c.rsplit("/", 1)[1][:-4].encode() for c in chaves}
        with open(f"{ANOT}/deteccao.jsonl", "rb") as fh:
            for l in fh:
                if any(p in l for p in pares) and any(s in l for s in stems):
                    trecho = [l[max(0, l.find(s) - 20):l.find(s) + 200] for s in stems if s in l]
                    print("  026 deteccao.jsonl:", trecho[0][:240])

    # chaves das partes ja gravadas pelo 040
    alvo = set(q["key"])
    for p in sorted(glob.glob(f"{AV}/output/*_frames_s0_[0-9][0-9][0-9][0-9].npz")):
        if os.path.islink(p):
            continue
        with np.load(p, allow_pickle=False) as d:
            k, e = d["keys"], d["embeddings"]
        fora = [str(x) for x in k if str(x) not in alvo]
        nrm = np.linalg.norm(e.astype(np.float32), axis=1)
        if fora or not np.isfinite(e).all():
            print(f"  {os.path.basename(p)}: {len(k)} chaves, fora da lista {len(fora)} {fora[:3]}, finito {np.isfinite(e).all()}")
    print("partes do 040 conferidas (so aparecem acima as com problema)", flush=True)

    if GRAVAR and difs and len(novas) == n_arq and len(difs) <= 10:
        os.link(f"{DATA}/fontes.tsv", f"{DATA}/fontes.tsv.042bak")
        with open(f"{DATA}/fontes.tsv.tmp", "wb") as fh:
            fh.writelines(novas)
        os.replace(f"{DATA}/fontes.tsv.tmp", f"{DATA}/fontes.tsv")
        print(f"fontes.tsv regravado ({len(difs)} linhas corrigidas); original em fontes.tsv.042bak")
    elif difs:
        print("NAO regravado (sem --gravar, ou diferencas demais / contagem diferente)")


if __name__ == "__main__":
    main()
