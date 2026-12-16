"""069: figura de exemplos (mesmos frames do 068) anonimizada com as funcoes do pipeline de release:
construction/blur_faces.py (rostos que nao sao o alvo: GaussianBlur; textos na tela: deteccao EasyOCR + pixelizacao;
caixa do alvo restaurada) e construction/qr_pass.py (QR codes: deteccao OpenCV/WeChat + pixelizacao).
Gera duas versoes: sem e com a linha de erros de selecao. Le so; escreve checks/figura_exemplos_anonimizada/ (pasta nova).
"""
import json
import os
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, "/home/adsouza/pipelineV2/construction")
import blur_faces as bf  # noqa: E402
import qr_pass as qp  # noqa: E402

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
H = os.path.expanduser("~/pipelineV2/checks")
OUT = f"{H}/figura_exemplos_anonimizada"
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

FW, FH, CS = 400, 225, 225
# parametros padrao do blur_faces.py
TXT = SimpleNamespace(text_min_size=8, text_threshold=0.5, text_low=0.3, text_link=0.4, text_canvas=1920)
BLUR_MARGIN, TEXT_MARGIN, QR_MARGIN = 0.2, 0.15, 0.15
reader = bf.make_text_reader(use_gpu=False)
dets, qr_label = qp.make_detectors("")
print(f"detectores de QR: {[k for k, _ in dets]} ({qr_label})")
LOG = []


def as_txt_face(b):
    x1, y1, x2, y2 = b
    return {"BB_X": x1, "BB_Y": y1, "BB_WIDTH": x2 - x1, "BB_HEIGHT": y2 - y1}


def anonimizar(key, borrar_alvo, terceiros):
    """Mesmo fluxo do render_and_write do blur_faces.py, mais o passo de QR do qr_pass.py."""
    r = cand.loc[key]
    path = f"{V3}/frames/{r.PID}/{r.VIDEO_ID}/selected/{r.FRAME}"
    img = cv2.imread(path)
    Hh, W = img.shape[:2]
    faces = json.load(open(f"{V3}/frames/{r.PID}/{r.VIDEO_ID}/bboxes.json"))[r.FRAME]["faces"]
    alvo = [as_txt_face(f["bbox"]) for f in faces if f["alvo"]]
    outros = [as_txt_face(f["bbox"]) for f in faces if not f["alvo"]]
    out = img.copy()
    a_borrar = (outros if terceiros else []) + (alvo if borrar_alvo else [])
    face_changed = bf.blur_faces_inplace(out, a_borrar, BLUR_MARGIN)
    txt = bf.detect_text_boxes(reader, img, TXT)
    qr = qp.detect_qr_boxes(img, dets)
    changed = bf.pixelate_inplace(out, txt, TEXT_MARGIN) + qp.pixelate_inplace(out, qr, QR_MARGIN)
    restored = False
    if not borrar_alvo:  # restaura a caixa do alvo se texto/QR a tocou (como no pipeline)
        keep = [bf.expanded_box(f, 0.0, W, Hh) for f in alvo]
        restored = bf.restore_boxes(out, img, keep, changed)
    ainda_qr = qp.still_decodable(out, dets)
    LOG.append(f"{key}: rostos {len(faces)} (borrados {len(face_changed)}) | textos {len(txt)} | QR {len(qr)} "
               f"| alvo restaurado {restored} | QR ainda decodificavel {ainda_qr}")
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)), r


def celula(key, borrar_alvo=False, terceiros=True):
    img, r = anonimizar(key, borrar_alvo, terceiros)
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


CEL = {k: celula(k) for _, ks in LINHAS for k in ks if k}
CEL_ERR = [celula(k, borrar_alvo=(j == 0), terceiros=(j == 0)) for j, (k, _) in enumerate(ERROS)]
tit = ["Portrait", "Easy (similarity $\\geq$ 0.60)", "Medium", "Hard (similarity $\\leq$ 0.30)"]

for nome, com_erros in (("F6_exemplos", False), ("F6_exemplos_com_erros", True)):
    n = len(LINHAS) + int(com_erros)
    fig = plt.figure(figsize=(7.16, 0.92 * n))
    gs = fig.add_gridspec(n, 4, width_ratios=[0.42, 1, 1, 1], wspace=0.04, hspace=0.30)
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
            im, lab = CEL[k]
            ax.imshow(im)
            ax.text(0.5, -0.04, lab, ha="center", va="top", fontsize=5.5, transform=ax.transAxes)
    for c in range(4):
        p = gs[0, c].get_position(fig)
        fig.text((p.x0 + p.x1) / 2, p.y1 + 0.012, tit[c], ha="center", va="bottom", fontsize=7)
    if com_erros:
        ax = fig.add_subplot(gs[len(LINHAS), 0])
        ax.axis("off")
        ax.text(0.5, 0.5, "Selection\nerrors", ha="center", va="center", fontsize=7, transform=ax.transAxes)
        for j, ((k, txt), (im, lab)) in enumerate(zip(ERROS, CEL_ERR)):
            ax = fig.add_subplot(gs[len(LINHAS), j + 1])
            ax.axis("off")
            ax.imshow(im)
            ax.text(0.5, -0.04, f"{txt}\n{lab}", ha="center", va="top", fontsize=5, transform=ax.transAxes)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{nome}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
print("\n".join(LOG))
print("arquivos:", sorted(os.listdir(OUT)))
print("\n069_figura_exemplos_anon done")
