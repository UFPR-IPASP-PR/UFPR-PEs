from pathlib import Path

import numpy as np

from base import MODELS_DIR, FaceEncoder, l2_normalize

# TorchScript tracado a partir do IR_101 + CurricularFace_Backbone.pth
# (checkpoint oficial, HuangYG123/CurricularFace). O Backbone.forward()
# original retorna (embedding, conv_out); o artefato tracado ja descarta
# conv_out, entao aqui so sobra o tensor de 512-d. Self-contained: nao
# depende do clone do repositorio pra carregar.
DEFAULT_WEIGHTS = MODELS_DIR / "CurricularFace_Backbone_scripted.pt"


class CurricularFace(FaceEncoder):

    name = "curricularface"
    channel_order = "RGB"
    needs_keypoints = False
    dim = 512

    def __init__(self, weights=None, gpu=0, verbose=True):
        import torch

        self.torch = torch
        self.weights = Path(weights or DEFAULT_WEIGHTS)
        if not self.weights.exists():
            raise FileNotFoundError(f"pesos CurricularFace nao encontrados "
                                    f"em {self.weights}")
        self.device = torch.device("cpu" if gpu < 0 else f"cuda:{gpu}")
        self.model = torch.jit.load(str(self.weights),
                                    map_location=self.device)
        self.model.eval()
        if verbose:
            print(f"[curricularface] {self.weights.name}, device "
                  f"{self.device}", flush=True)

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "preprocess": "((x / 255) - 0.5) / 0.5, NCHW, 112x112 (IR_101 "
                          "tracado via TorchScript)",
        }

    def embed(self, crops, keypoints=None):
        torch = self.torch
        tensor = torch.from_numpy(self._batch(crops)).to(self.device)
        with torch.no_grad():
            saida = self.model(tensor)
        return l2_normalize(saida.float().cpu().numpy())
