"""031: mural dos frames com rosto nitido (FIQA easy, tercis v2) e similaridade
baixa com a galeria (ArcFace hard), para conferir visualmente se sao outra
pessoa com o PID errado. Le saidas do 029/030 e as anotacoes do frame_validator;
escreve so na pasta de saida passada em --out."""
import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

EV = "/nobackup1/adsouza/v2snap_eval2020"
V3 = Path("/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3")
FRAMES = V3 / "frames"
GAL = V3 / "image_gallery"
ANN = Path.home() / "pipelineV2/construction/frame_validator/annotations"
H = 200
FONT = None


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def serie(path):
    d = np.load(path)
    k = d["keys"].astype(str)
    return pd.Series(d["estrato"].astype(str), index=k), pd.Series(d["valor"], index=k)


def carregar_anotacoes():
    pids, fp, fn = set(), set(), set()
    for f in ANN.glob("*.json"):
        r = json.loads(f.read_text())
        pids.add(str(r.get("pid", f.stem)))
        for e in r.get("errors", []):
            p = e["path"].split("/")
            chave = (p[0], p[1], Path(p[-1]).stem)
            (fp if e["type"] == "false_positive" else fn).add(chave)
    return pids, fp, fn


def achar_frame(pid, vid, nome):
    for pasta in ("selected", "discarded"):
        p = FRAMES / pid / vid / pasta / nome
        if p.exists():
            return p
    return None


def achar_galeria(pid):
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = GAL / f"{pid}{ext}"
        if p.exists():
            return p
    return None


def altura(img, h=H):
    w = max(1, round(img.width * h / img.height))
    return img.resize((w, h), Image.LANCZOS)


def vazio(w, txt):
    im = Image.new("RGB", (w, H), (60, 60, 60))
    ImageDraw.Draw(im).text((8, H // 2 - 8), txt, fill=(230, 230, 230), font=font(16))
    return im


def painel(i, r):
    g = achar_galeria(r.PID)
    gi = altura(Image.open(g).convert("RGB")) if g else vazio(160, "sem galeria")
    gi = gi.crop((0, 0, min(gi.width, 220), H))
    ci = Image.open(r.crop_path).convert("RGB").resize((H, H), Image.LANCZOS)
    fpth = achar_frame(r.PID, r.VIDEO_ID, r.FRAME)
    if fpth:
        fr = Image.open(fpth).convert("RGB")
        d = ImageDraw.Draw(fr)
        lw = max(3, fr.width // 300)
        d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=(255, 40, 40), width=lw)
        fi = altura(fr)
        if fi.width > 380:
            fi = fi.resize((380, round(H * 380 / fi.width)), Image.LANCZOS)
            pad = Image.new("RGB", (380, H), (30, 30, 30))
            pad.paste(fi, (0, (H - fi.height) // 2))
            fi = pad
    else:
        fi = vazio(380, "frame nao encontrado")
    W = gi.width + ci.width + fi.width + 20
    tile = Image.new("RGB", (W, H + 52), (255, 255, 255))
    x = 0
    for im in (gi, ci, fi):
        tile.paste(im, (x, 0))
        x += im.width + 10
    d = ImageDraw.Draw(tile)
    l1 = (f"#{i}  PID {r.PID}  {r.VIDEO_ID}  rosto {int(r.y2 - r.y1)}px  "
          f"rostos no frame {r.n_rostos}  {r.DS_COR_RACA}")
    l2 = (f"sim verif {r.sim_alvo:.2f} | ArcFace galeria {r.cs:.2f} | FIQA {r.fq:.2f} | "
          f"KP-RPE r1 {'acerta' if r.hit else 'erra'} | anotacao: {r.anot}")
    d.text((4, H + 4), l1, fill=(0, 0, 0), font=font(15))
    d.text((4, H + 26), l2, fill=(150, 0, 0) if not r.hit else (0, 100, 0), font=font(15))
    return tile


def pagina(tiles, titulo, dest, cols=2):
    tw = max(t.width for t in tiles)
    th = max(t.height for t in tiles)
    linhas = (len(tiles) + cols - 1) // cols
    pg = Image.new("RGB", (cols * tw + (cols + 1) * 16, linhas * (th + 16) + 60), (235, 235, 235))
    ImageDraw.Draw(pg).text((16, 16), titulo, fill=(0, 0, 0), font=font(22))
    for k, t in enumerate(tiles):
        pg.paste(t, (16 + (k % cols) * (tw + 16), 60 + (k // cols) * (th + 16)))
    pg.save(dest, optimize=True)
    print("gravado", dest, pg.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-controle", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)

    q = pd.read_parquet(f"{EV}/data/queries.parquet")
    q["key"] = [os.path.relpath(p, f"{EV}/crops_root") for p in q.crop_path]
    q = q.set_index("key")
    e_fq, v_fq = serie(f"{EV}/output_fiqaq/estratos_fiqaq_tercis.npz")
    e_cs, v_cs = serie(f"{EV}/output/estratos_cs.npz")
    p = np.load(f"{EV}/output/perframe_kprpe.npz")
    hit = pd.Series(p["hit"], index=p["keys"].astype(str))
    q["efq"], q["fq"], q["ecs"], q["cs"], q["hit"] = e_fq, v_fq, e_cs, v_cs, hit
    q["stem"] = [Path(f).stem for f in q.FRAME]

    pids_ann, fp, fn = carregar_anotacoes()
    chave = list(zip(q.PID, q.VIDEO_ID, q.stem))
    q["anot"] = np.where([c in fp for c in chave], "marcado FP",
                np.where([c in fn for c in chave], "marcado FN",
                np.where(q.PID.isin(pids_ann), "PID anotado, frame ok", "PID nao anotado")))
    print(f"anotacoes: {len(pids_ann)} PIDs, {len(fp)} frames FP, {len(fn)} frames FN")

    print("\n=== cruzamento com o frame_validator por celula (FIQA tercis x ArcFace)")
    t = q.groupby(["efq", "ecs"]).agg(n=("hit", "size"), pids=("PID", "nunique"),
                                      kprpe_r1=("hit", "mean"))
    an = q[q.anot != "PID nao anotado"]
    t["frames_em_pid_anotado"] = an.groupby(["efq", "ecs"]).size()
    t["marcado_FP"] = an[an.anot == "marcado FP"].groupby(["efq", "ecs"]).size()
    t["pct_FP_entre_anotados"] = (100 * t.marcado_FP / t.frames_em_pid_anotado).round(1)
    print(t.fillna(0).to_string())

    cel = q[(q.efq == "easy") & (q.ecs == "hard")]
    print(f"\ncelula FIQA easy x ArcFace hard: {len(cel)} frames, {cel.PID.nunique()} PIDs, "
          f"{cel.VIDEO_ID.nunique()} videos")
    por_pid = cel.groupby("PID").size()
    print("frames por PID na celula:", por_pid.describe()[["mean", "50%", "max"]].round(1).to_dict(),
          "| PIDs com >=20 frames:", int((por_pid >= 20).sum()))
    print("por origem:", cel.origem.value_counts().to_dict(), "| por banda:", cel.banda.value_counts().to_dict())
    print("rostos no frame:", cel.n_rostos.clip(upper=5).value_counts().sort_index().to_dict(),
          "| (resto da amostra:", q.n_rostos.clip(upper=5).value_counts(normalize=True).sort_index().round(3).to_dict(), ")")
    print("anotacao na celula:", Counter(cel.anot))
    cel.reset_index()[["key", "PID", "VIDEO_ID", "FRAME", "sim_alvo", "cs", "fq", "hit", "n_rostos", "anot"]] \
        .to_csv(f"{a.out}/celula_fiqa_easy_cs_hard.csv", index=False)

    rng = random.Random(a.seed)
    pids = sorted(cel.PID.unique())
    rng.shuffle(pids)
    amostra = [cel[cel.PID == pid].sample(1, random_state=a.seed).iloc[0] for pid in pids[:a.n]]
    ctrl_df = q[(q.efq == "easy") & (q.ecs == "easy")]
    ctrl = [r for _, r in ctrl_df.sample(a.n_controle, random_state=a.seed).iterrows()]

    lista = []
    for i, r in enumerate(amostra, 1):
        lista.append({"n": i, "PID": r.PID, "VIDEO_ID": r.VIDEO_ID, "FRAME": r.FRAME, "sim_verif": r.sim_alvo,
                      "arcface": round(float(r.cs), 4), "fiqa": round(float(r.fq), 4), "kprpe_acerta": bool(r.hit),
                      "anotacao": r.anot, "veredito": ""})
    pd.DataFrame(lista).to_csv(f"{a.out}/amostra_para_conferir.csv", index=False)

    por_pag = 20
    for s in range(0, len(amostra), por_pag):
        tiles = [painel(i, r) for i, r in enumerate(amostra[s:s + por_pag], s + 1)]
        pagina(tiles, f"FIQA easy x ArcFace hard (rosto nitido, nao parece a galeria) - {s + 1} a {s + len(tiles)} "
                      f"| galeria | crop 112 | frame com bbox", f"{a.out}/mural_{s // por_pag + 1:02d}.png")
    tiles = [painel(i, r) for i, r in enumerate(ctrl, 1)]
    pagina(tiles, "CONTROLE: FIQA easy x ArcFace easy (devem ser a mesma pessoa)", f"{a.out}/mural_controle.png")
    print("\nverificados:", sum(1 for r in amostra if achar_frame(r.PID, r.VIDEO_ID, r.FRAME)), "de", len(amostra),
          "frames inteiros encontrados;", sum(1 for r in amostra if achar_galeria(r.PID)), "galerias")


if __name__ == "__main__":
    main()
