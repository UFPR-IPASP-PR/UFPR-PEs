"""047: o ONNX do LVFace usado nas avaliacoes foi exportado localmente do .pt oficial (hash do .pt confere com o
oficial). Compara, nos mesmos recortes, os embeddings do nosso ONNX com os do ONNX oficial publicado pela ByteDance
(bytedance-research/LVFace, LVFace-B_Glint360K/LVFace-B_Glint360K.onnx).

uso: python conferir_onnx_lvface.py <onnx_oficial> <lista_relativa> <raiz> <saida.npz>
"""
import sys

import numpy as np

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
from base import MODELS_DIR, build_encoder  # noqa: E402
from embed import resize_crop  # noqa: E402
from faces import read_rgb  # noqa: E402

oficial, lista, raiz, saida = sys.argv[1:5]
rels = [l.strip() for l in open(lista) if l.strip()]
crops = [resize_crop(read_rgb(f"{raiz}/{r}")) for r in rels]
print(f"recortes: {len(crops)}")

embs, info = {}, {}
for nome, w in (("nosso", MODELS_DIR / "LVFace-B_Glint360K.onnx"), ("oficial", oficial)):
    enc = build_encoder("lvface", weights=str(w), gpu=0)
    s = enc.session
    info[nome] = [(i.name, i.shape) for i in s.get_inputs()], [(o.name, o.shape) for o in s.get_outputs()]
    embs[nome] = np.concatenate([enc.embed(crops[i:i + 50]) for i in range(0, len(crops), 50)])
    print(f"{nome}: {w} | entradas {info[nome][0]} | saidas {info[nome][1]} | emb {embs[nome].shape}")

a, b = embs["nosso"], embs["oficial"]
cos = (a * b).sum(1)
print(f"cosseno nosso x oficial (mesmo recorte): min {cos.min():.6f} | mediana {np.median(cos):.6f} | "
      f"media {cos.mean():.6f} | max {cos.max():.6f}")
print(f"recortes com cosseno < 0,999: {(cos < 0.999).sum()} | < 0,99: {(cos < 0.99).sum()}")
# a ordem dos vizinhos tambem precisa bater: matriz de similaridade entre recortes
sa, sb = a @ a.T, b @ b.T
iu = np.triu_indices(len(a), 1)
print(f"similaridade entre recortes, nosso x oficial: correlacao {np.corrcoef(sa[iu], sb[iu])[0, 1]:.6f} | "
      f"diferenca absoluta max {np.abs(sa - sb).max():.6f}")
for flip in (False, True):
    if flip:
        enc = build_encoder("lvface", weights=str(oficial), gpu=0, verbose=False)
        enc.channel_order = "BGR" if enc.channel_order == "RGB" else "RGB"
        c = np.concatenate([enc.embed(crops[i:i + 50]) for i in range(0, len(crops), 50)])
        print(f"controle: oficial com canal trocado x oficial: cosseno mediano {np.median((c * b).sum(1)):.4f} "
              f"(se ~1, o modelo e insensivel ao canal e o gate nao podia medir isso)")
np.savez(saida, keys=np.array(rels), nosso=a, oficial=b, cos=cos)
veredito = "IGUAIS" if cos.min() > 0.999 else ("PROXIMOS" if np.median(cos) > 0.99 else "DIFERENTES")
print(f"VEREDITO: {veredito}")
