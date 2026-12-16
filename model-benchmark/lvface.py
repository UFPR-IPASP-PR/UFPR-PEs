from pathlib import Path

import numpy as np

from base import MODELS_DIR, FaceEncoder, l2_normalize
from faces import limit_ort_threads

DEFAULT_WEIGHTS = MODELS_DIR / "LVFace-B_Glint360K.onnx"

MEAN = 127.5
SCALE = 127.5


class LVFace(FaceEncoder):

    name = "lvface"
    channel_order = "RGB"
    needs_keypoints = False
    conda_env = "fr-onnx"

    def __init__(self, weights=None, gpu=0, verbose=True, ort_threads=4):
        import onnxruntime as ort

        limit_ort_threads(ort_threads)
        self.weights = Path(weights or DEFAULT_WEIGHTS)
        if not self.weights.exists():
            raise FileNotFoundError(f"pesos LVFace nao encontrados em "
                                    f"{self.weights}")
        if gpu < 0:
            providers = ["CPUExecutionProvider"]
        else:
            providers = [("CUDAExecutionProvider", {"device_id": gpu}),
                         "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.weights),
                                            providers=providers)
        entrada = self.session.get_inputs()[0]
        self.input_name = entrada.name
        self.input_size = entrada.shape[2] if len(entrada.shape) == 4 else 112
        if not isinstance(self.input_size, int):
            self.input_size = 112
        self.dim = self.session.get_outputs()[0].shape[-1]
        if not isinstance(self.dim, int):
            self.dim = 512
        if verbose:
            print(f"[lvface] {self.weights.name}, entrada {entrada.shape}, "
                  f"dim {self.dim}, providers "
                  f"{self.session.get_providers()}", flush=True)

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "preprocess": f"(x - {MEAN}) / {SCALE}, NCHW, "
                          f"{self.input_size}x{self.input_size}",
        }

    def embed(self, crops, keypoints=None):
        lote = self._batch(crops)
        saida = self.session.run(None, {self.input_name: lote})[0]
        return l2_normalize(np.asarray(saida, dtype=np.float32))
