from pathlib import Path

import numpy as np

from base import MODELS_DIR, FaceEncoder, l2_normalize

# TorchScript tracado a partir do iresnet100 + ElasticFace_backbone.pth
# (checkpoint oficial, fdbtrs/ElasticFace). Self-contained: nao depende do
# clone do repositorio nem da definicao da classe original pra carregar.
DEFAULT_WEIGHTS = MODELS_DIR / "ElasticFace_backbone_scripted.pt"


class ElasticFace(FaceEncoder):

    name = "elasticface"
    channel_order = "RGB"
    needs_keypoints = False
    dim = 512

    def __init__(self, weights=None, gpu=0, verbose=True):
        import torch

        self.torch = torch
        self.weights = Path(weights or DEFAULT_WEIGHTS)
        if not self.weights.exists():
            raise FileNotFoundError(f"pesos ElasticFace nao encontrados em "
                                    f"{self.weights}")
        self.device = torch.device("cpu" if gpu < 0 else f"cuda:{gpu}")
        self.model = torch.jit.load(str(self.weights),
                                    map_location=self.device)
        self.model.eval()
        if verbose:
            print(f"[elasticface] {self.weights.name}, device "
                  f"{self.device}", flush=True)

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "preprocess": "((x / 255) - 0.5) / 0.5, NCHW, 112x112 "
                          "(iresnet100 tracado via TorchScript a partir do "
                          "checkpoint oficial)",
        }

    def embed(self, crops, keypoints=None):
        torch = self.torch
        tensor = torch.from_numpy(self._batch(crops)).to(self.device)
        with torch.no_grad():
            saida = self.model(tensor)
        return l2_normalize(saida.float().cpu().numpy())
