import sys
from pathlib import Path

import numpy as np

from base import MODELS_DIR, FaceEncoder, l2_normalize

ADAFACE_ROOT = MODELS_DIR / "AdaFace"

ARCHITECTURES = {
    "ir_18": "ir_18",
    "ir_34": "ir_34",
    "ir_50": "ir_50",
    "ir_se_50": "ir_se_50",
    "ir_101": "ir_101",
}


def architecture_from_name(nome):
    baixo = nome.lower()
    if "ir101" in baixo or "ir_101" in baixo or "r100" in baixo:
        return "ir_101"
    if "ir50" in baixo or "ir_50" in baixo:
        return "ir_50"
    if "ir18" in baixo or "ir_18" in baixo:
        return "ir_18"
    if "ir34" in baixo or "ir_34" in baixo:
        return "ir_34"
    return None


class AdaFace(FaceEncoder):

    name = "adaface"
    channel_order = "BGR"
    needs_keypoints = False
    dim = 512
    requires_weights = True

    def __init__(self, weights=None, gpu=0, verbose=True, architecture=None,
                 root=None):
        import torch

        self.torch = torch
        self.root = Path(root or ADAFACE_ROOT)
        if weights is None:
            raise ValueError(
                "AdaFace exige --weights apontando para o .ckpt "
                "(ex.: adaface_ir101_webface12m.ckpt)")
        self.weights = Path(weights)
        if not self.weights.exists():
            raise FileNotFoundError(f"pesos AdaFace nao encontrados em "
                                    f"{self.weights}")
        if not (self.root / "net.py").exists():
            raise FileNotFoundError(f"clone do AdaFace nao encontrado em "
                                    f"{self.root}")

        self.architecture = (architecture
                             or architecture_from_name(self.weights.name))
        if self.architecture not in ARCHITECTURES:
            raise ValueError(
                f"nao deu para inferir a arquitetura de {self.weights.name}; "
                f"passe --architecture entre {sorted(ARCHITECTURES)}")

        raiz = str(self.root)
        if raiz not in sys.path:
            sys.path.insert(0, raiz)
        import net

        self.device = torch.device("cpu" if gpu < 0 else f"cuda:{gpu}")
        modelo = net.build_model(self.architecture)
        bruto = torch.load(str(self.weights), map_location="cpu")
        estado = bruto.get("state_dict", bruto)
        estado = {k[6:]: v for k, v in estado.items() if k.startswith("model.")}
        if not estado:
            raise RuntimeError(
                f"{self.weights} nao tem chaves com prefixo 'model.': nao "
                f"parece um checkpoint de treino do AdaFace")
        modelo.load_state_dict(estado)
        modelo.eval().to(self.device)
        self.model = modelo
        if verbose:
            print(f"[adaface] {self.weights.name}, arquitetura "
                  f"{self.architecture}, device {self.device}", flush=True)

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "architecture": self.architecture,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "preprocess": "((x / 255) - 0.5) / 0.5, NCHW, 112x112",
        }

    def embed(self, crops, keypoints=None):
        torch = self.torch
        tensor = torch.from_numpy(self._batch(crops)).to(self.device)
        with torch.no_grad():
            feature, _ = self.model(tensor)
        return l2_normalize(feature.float().cpu().numpy())