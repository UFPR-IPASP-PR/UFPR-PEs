"""062: controle de sanidade do pre-processamento de cada modelo no LFW (6.000 pares do protocolo padrao,
imagens ja alinhadas em 112x112 do lfw.bin do insightface). Acuracia de verificacao em 10 folds, limiar
escolhido nos 9 folds de treino, cosseno, sem flip (como na avaliacao do paper). So leitura.
Uso: python sanidade_lfw_modelos.py --model adaface
"""
import argparse
import pickle
import sys

import numpy as np

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
import base  # noqa: E402

LFW = "/nobackup1/bjgbiesseck/1_CASIA-WebFace/faces_webface_112x112/lfw.bin"
# template de 5 pontos do ArcFace para a imagem alinhada 112x112 (x, y)
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def decode(b):
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(img[:, :, ::-1])
    except ImportError:
        import io
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def acc_10fold(sim, same):
    n = len(sim)
    folds = np.array_split(np.arange(n), 10)
    th = np.arange(-1, 1, 0.001)
    accs, ths = [], []
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f)
        a_tr = [((sim[tr] >= t) == same[tr]).mean() for t in th]
        t = th[int(np.argmax(a_tr))]
        accs.append(((sim[f] >= t) == same[f]).mean())
        ths.append(t)
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(ths))


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--weights", default=None)
a = ap.parse_args()

with open(LFW, "rb") as fh:
    bins, same = pickle.load(fh, encoding="bytes")
same = np.asarray(same, bool)
imgs = [decode(b) for b in bins]
assert len(imgs) == 2 * len(same) == 12000, (len(imgs), len(same))
assert all(i.shape == (112, 112, 3) for i in imgs)
print(f"LFW: {len(imgs)} imagens, {len(same)} pares ({same.sum()} mesmo, {(~same).sum()} diferentes)")

enc = base.build_encoder(a.model, weights=a.weights, gpu=0, verbose=False)
kps = [TEMPLATE] * len(imgs) if enc.needs_keypoints else None
emb = []
for i in range(0, len(imgs), 256):
    emb.append(enc.embed(imgs[i:i + 256], kps[i:i + 256] if kps else None))
emb = np.concatenate(emb)
assert emb.shape[0] == len(imgs) and np.isfinite(emb).all()
sim = (emb[0::2] * emb[1::2]).sum(1)
acc, sd, t = acc_10fold(sim, same)
print(f"RESULTADO {a.model}: acuracia LFW {100 * acc:.2f}% (dp entre folds {100 * sd:.2f}) | limiar medio {t:.3f} "
      f"| cosseno mediano mesmo {np.median(sim[same]):.3f}, diferente {np.median(sim[~same]):.3f}")
