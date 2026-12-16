from pathlib import Path

import numpy as np

from base import MODELS_DIR, FaceEncoder, l2_normalize

# TorchScript tracado a partir do iresnet100 + o checkpoint ja limpo
# (mirror BooBooWu/Vec2Face no HuggingFace, sem o prefixo module./features.
# do checkpoint de treino original). Self-contained: nao depende do clone
# do repositorio nem da logica de remapeamento de chaves pra carregar.
DEFAULT_WEIGHTS = MODELS_DIR / "magface_scripted.pt"


class MagFace(FaceEncoder):

    name = "magface"
    # Estes pesos (magface-r100-glint360k do Vec2Face) foram treinados com o
    # pipeline do arcface_torch, nao com o do MagFace oficial. O check de
    # 09/11/2026 (checks/015 e 016) mostrou RGB e [-1,1] vencendo as outras
    # 3 combinacoes (z +14 contra BGR, +10 contra [0,1]). Antes era BGR, [0,1].
    channel_order = "RGB"
    norm_range = "[-1,1]"
    needs_keypoints = False
    dim = 512

    def __init__(self, weights=None, gpu=0, verbose=True):
        import torch

        self.torch = torch
        self.weights = Path(weights or DEFAULT_WEIGHTS)
        if not self.weights.exists():
            raise FileNotFoundError(f"pesos MagFace nao encontrados em "
                                    f"{self.weights}")
        self.device = torch.device("cpu" if gpu < 0 else f"cuda:{gpu}")
        self.model = torch.jit.load(str(self.weights),
                                    map_location=self.device)
        self.model.eval()
        if verbose:
            print(f"[magface] {self.weights.name}, device {self.device}",
                  flush=True)

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "norm_range": self.norm_range,
            "preprocess": "(x - 127.5) / 127.5, NCHW, 112x112, RGB "
                          "(iresnet100 tracado via TorchScript; pre-"
                          "processamento do arcface_torch, com que estes "
                          "pesos Glint360K do Vec2Face foram treinados)",
        }

    def embed(self, crops, keypoints=None):
        torch = self.torch
        tensor = torch.from_numpy(self._batch(crops)).to(self.device)
        with torch.no_grad():
            saida = self.model(tensor)
        return l2_normalize(saida.float().cpu().numpy())
