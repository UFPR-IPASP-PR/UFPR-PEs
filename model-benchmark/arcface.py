import os
from pathlib import Path

import numpy as np

from base import FaceEncoder, l2_normalize
from faces import limit_ort_threads

DEFAULT_WEIGHTS = Path(os.path.expanduser(
    "~/.insightface/models/antelopev2/glintr100.onnx"))


class ArcFace(FaceEncoder):

    name = "arcface"
    channel_order = "BGR"
    needs_keypoints = False
    dim = 512

    def __init__(self, weights=None, gpu=0, verbose=True, ort_threads=4):
        limit_ort_threads(ort_threads)
        from insightface.model_zoo import get_model

        self.weights = Path(weights or DEFAULT_WEIGHTS)
        if not self.weights.exists():
            raise FileNotFoundError(f"pesos ArcFace nao encontrados em "
                                    f"{self.weights}")
        self.model = get_model(str(self.weights))
        self.model.prepare(ctx_id=gpu)
        if verbose:
            print(f"[arcface] {self.weights.name}, gpu {gpu} "
                  f"(modelo de DIAGNOSTICO, nao entra na avaliacao "
                  f"consolidada — ADR-0010)", flush=True)

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "preprocess": "get_feat do insightface (127.5/128, swapRB), "
                          "112x112",
        }

    def embed(self, crops, keypoints=None):
        feats = self.model.get_feat(self._order(crops))
        return l2_normalize(np.asarray(feats, dtype=np.float32))
