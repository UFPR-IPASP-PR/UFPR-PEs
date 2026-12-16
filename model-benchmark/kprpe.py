import os
import sys
from pathlib import Path

import numpy as np

from base import CROP_SIZE, MODELS_DIR, FaceEncoder, l2_normalize

DEFAULT_ROOT = (MODELS_DIR / "CVLFace" / "cvlface_cache" / "minchul"
                / "cvlface_adaface_vit_base_kprpe_webface12m")


def load_local_model(path):
    from transformers import AutoModel

    path = str(path)
    cwd = os.getcwd()
    os.chdir(path)
    sys.path.insert(0, path)
    try:
        modelo = AutoModel.from_pretrained(path, trust_remote_code=True)
    finally:
        os.chdir(cwd)
        sys.path.pop(0)
    return modelo


class KPRPE(FaceEncoder):

    name = "kprpe"
    channel_order = "RGB"
    needs_keypoints = True
    dim = 512
    conda_env = "fr-kprpe"
    kps_scale = CROP_SIZE
    kps_order = "xy"

    def __init__(self, weights=None, gpu=0, verbose=True):
        import torch

        self.torch = torch
        self.weights = Path(weights or DEFAULT_ROOT)
        if not (self.weights / "config.json").exists():
            raise FileNotFoundError(
                f"repositorio local do KP-RPE nao encontrado em "
                f"{self.weights} (esperado config.json + wrapper.py + "
                f"model.safetensors)")
        self.device = torch.device("cpu" if gpu < 0 else f"cuda:{gpu}")
        modelo = load_local_model(self.weights)
        modelo.eval().to(self.device)
        self.model = modelo
        if verbose:
            print(f"[kprpe] {self.weights.name}, device {self.device}",
                  flush=True)

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "preprocess": "((x / 255) - 0.5) / 0.5, NCHW, 112x112, "
                          "keypoints (x, y) normalizados em [0, 1]",
        }

    def embed(self, crops, keypoints=None):
        torch = self.torch
        if keypoints is None:
            raise ValueError("KP-RPE exige keypoints por imagem")
        tensor = torch.from_numpy(self._batch(crops)).to(self.device)

        kps = np.stack(keypoints).astype(np.float32) / float(self.kps_scale)
        if self.kps_order == "yx":
            kps = kps[:, :, ::-1].copy()
        kps = torch.from_numpy(kps).to(self.device)

        with torch.no_grad():
            saida = self.model(tensor, kps)
        if isinstance(saida, (tuple, list)):
            saida = saida[0]
        return l2_normalize(saida.float().cpu().numpy())