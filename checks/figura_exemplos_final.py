"""068: como o 067, sem borrar o rosto ao vivo do 2142 no erro (b) (o detector marcou o logo como alvo).
067: refaz a figura do 066: borra os rostos de terceiros (bboxes.json, alvo=false; no erro (a) tambem o rosto
selecionado, que e de outra pessoa), rotulos em duas linhas, titulos alinhados, menos espaco vazio.
066: figura de exemplos do paper (so identidades que autorizaram o uso da imagem; frames escolhidos nas folhas
do 065). Linhas = identidades; colunas = retrato, easy, medium, hard (estrato pelo glintr100). Cada celula: frame
inteiro (caixa em vermelho) + recorte do rosto com contexto. Ultima linha: dois erros de selecao.
Le so; escreve checks/figura_exemplos_v1/ (pasta nova).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import json  # noqa: E402

from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
H = os.path.expanduser("~/pipelineV2/checks")
OUT = f"{H}/figura_exemplos_final"
os.makedirs(OUT, exist_ok=False)
cand = pd.read_csv(f"{H}/candidatos_figura_exemplos/candidatos.csv", dtype={"PID": str}).set_index("key")

LINHAS = [
    ("89024", ["89024/hnm6daEhCOI/janelafull_f_0005_sim0.6795.png", "89024/1A23NF2QuZE/janelafull_f_0010_sim0.5631.png",
               "89024/aI7zBib0Djs/janela85_f_0020_sim0.2537.png"]),
    ("2142", ["2142/q9qXfocNNpI/janela10_f_0041_sim0.6428.png", "2142/K1R_qWQx_ro/janelafull_f_0058_sim0.4330.png",
              "2142/q9qXfocNNpI/janela10_f_0012_sim0.2570.png"]),
    ("41713", ["41713/v2blX0DANTg/janela50_f_0042_sim0.6754.png", "41713/cINM8a1_tcg/janelafull_f_0034_sim0.4946.png",
               "41713/LfGCFsS0nEQ/janela10_f_0055_sim0.2768.png"]),
    ("34941", [None, "34941/mEucm1PuTz8/janela10_f_0017_sim0.4097.png",
               "34941/mEucm1PuTz8/janela10_f_0026_sim0.2561.png"]),
]
ERROS = [("41713/TK6t4LwcjiM/janela30_f_0058_sim0.2530.png", "(a) another person (interpreter; blurred)"),
         ("2142/dlTPXIjazk8/janela10_f_0025_sim0.6738.png", "(b) target's photo in an on-screen logo")]

FW, FH, CS = 400, 225, 225  # frame 16:9 e recorte quadrado


BORRADOS = []


def borrar(img, caixa):
    x1, y1, x2, y2 = caixa
    w, h = x2 - x1, y2 - y1
    b = (int(max(0, x1 - .2 * w)), int(max(0, y1 - .25 * h)), int(min(img.size[0], x2 + .2 * w)),
         int(min(img.size[1], y2 + .2 * h)))
    reg = img.crop(b)
    reg = reg.resize((max(1, reg.size[0] // 12), max(1, reg.size[1] // 12))).resize(reg.size, Image.NEAREST)
    img.paste(reg.filter(ImageFilter.GaussianBlur(max(2, reg.size[0] // 10))), b[:2])


def celula(key, borrar_alvo=False, terceiros=True):
    r = cand.loc[key]
    img = Image.open(f"{V3}/frames/{r.PID}/{r.VIDEO_ID}/selected/{r.FRAME}").convert("RGB")
    faces = json.load(open(f"{V3}/frames/{r.PID}/{r.VIDEO_ID}/bboxes.json"))[r.FRAME]["faces"]
    n = 0
    for f in faces:
        if (terceiros and not f["alvo"]) or borrar_alvo:
            borrar(img, f["bbox"])
            n += 1
    BORRADOS.append((key, len(faces), n))
    W, Hh = img.size
    bw, bh = r.x2 - r.x1, r.y2 - r.y1
    cx, cy, lado = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, 1.6 * max(bw, bh)
    crop = img.crop((int(cx - lado / 2), int(cy - lado / 2), int(cx + lado / 2), int(cy + lado / 2))).resize((CS, CS))
    d = ImageDraw.Draw(img)
    d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=(230, 0, 0), width=max(3, W // 250))
    esc = min(FW / W, FH / Hh)
    fr = img.resize((max(1, int(W * esc)), max(1, int(Hh * esc))))
    tela = Image.new("RGB", (FW + 8 + CS, FH), "white")
    tela.paste(fr, ((FW - fr.size[0]) // 2, (FH - fr.size[1]) // 2))
    tela.paste(crop, (FW + 8, 0))
    return np.asarray(tela), f"sim. {r.sim:.2f} | CLIB-FIQA {r.fiqa:.2f} | {r.face_h:.0f} px"


fig = plt.figure(figsize=(7.16, 4.6))
gs = fig.add_gridspec(len(LINHAS) + 1, 4, width_ratios=[0.42, 1, 1, 1], wspace=0.04, hspace=0.30)
tit = ["Portrait", "Easy (similarity $\\geq$ 0.60)", "Medium", "Hard (similarity $\\leq$ 0.30)"]
for i, (pid, keys) in enumerate(LINHAS):
    ax = fig.add_subplot(gs[i, 0])
    ax.imshow(Image.open(f"{V3}/image_gallery/{pid}.jpg").convert("RGB"))
    ax.axis("off")
    for j, k in enumerate(keys):
        ax = fig.add_subplot(gs[i, j + 1])
        ax.axis("off")
        if k is None:
            ax.text(0.5, 0.5, "no frame in this stratum", ha="center", va="center", fontsize=6, color="0.4",
                    transform=ax.transAxes)
            continue
        im, lab = celula(k)
        ax.imshow(im)
        ax.text(0.5, -0.04, lab, ha="center", va="top", fontsize=5.5, transform=ax.transAxes)
for c in range(4):
    p = gs[0, c].get_position(fig)
    fig.text((p.x0 + p.x1) / 2, p.y1 + 0.012, tit[c], ha="center", va="bottom", fontsize=7)
ax = fig.add_subplot(gs[len(LINHAS), 0])
ax.axis("off")
ax.text(0.5, 0.5, "Selection\nerrors", ha="center", va="center", fontsize=7, transform=ax.transAxes)
for j, (k, txt) in enumerate(ERROS):
    ax = fig.add_subplot(gs[len(LINHAS), j + 1])
    ax.axis("off")
    im, lab = celula(k, borrar_alvo=(j == 0), terceiros=(j == 0))  # em (b) os dois rostos sao do proprio 2142
    ax.imshow(im)
    ax.text(0.5, -0.04, f"{txt}\n{lab}", ha="center", va="top", fontsize=5, transform=ax.transAxes)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/F6_exemplos.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.02)
print("figura salva:", sorted(os.listdir(OUT)))
for b in BORRADOS:
    print(f"borrados {b[0]}: {b[2]} de {b[1]} rostos")
for pid, keys in LINHAS:
    for k in keys + [None]:
        if k:
            r = cand.loc[k]
            print(f"{k} | estrato {r.estrato} | sim {r.sim:.4f} | fiqa {r.fiqa:.4f} ({r.fq}) | h {r.face_h:.1f}")
print("\n068_figura_exemplos done")
