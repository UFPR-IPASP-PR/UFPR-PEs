from pathlib import Path

import numpy as np

from base import MODELS_DIR, FaceEncoder, l2_normalize
from faces import limit_ort_threads

# Export ONNX oficial (Glint360K R200, a maior variante do TopoFR), hospedado
# no HF Space do autor da demo (developer0hye/TopoFR-Face-Recognition). Os
# checkpoints .pt originais do repo DanJun6737/TopoFR só existem no Google
# Drive/Baidu; esse ONNX evita portar o backbone IResNet inteiro (que no
# repo oficial embute o peso do classificador dentro da propria classe, com
# phase='infer' selecionando o caminho de inferencia).
DEFAULT_WEIGHTS = MODELS_DIR / "Glint360K_R200_TopoFR_9784.onnx"


class TopoFR(FaceEncoder):

    name = "topofr"
    channel_order = "RGB"
    needs_keypoints = False
    requires_weights = True
    conda_env = "fr-onnx"

    def __init__(self, weights=None, gpu=0, verbose=True, ort_threads=4):
        import onnxruntime as ort

        limit_ort_threads(ort_threads)
        self.weights = Path(weights or DEFAULT_WEIGHTS)
        if not self.weights.exists():
            raise FileNotFoundError(f"pesos TopoFR nao encontrados em "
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
        self.dim = self.session.get_outputs()[0].shape[-1]
        if not isinstance(self.dim, int):
            self.dim = 512
        if verbose:
            print(f"[topofr] {self.weights.name}, dim {self.dim}, "
                  f"providers {self.session.get_providers()}", flush=True)

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "preprocess": "((x / 255) - 0.5) / 0.5, NCHW, 112x112 (export "
                          "ONNX Glint360K R200, HF space "
                          "developer0hye/TopoFR-Face-Recognition)",
        }

    def embed(self, crops, keypoints=None):
        lote = self._batch(crops)
        saida = self.session.run(None, {self.input_name: lote})[0]
        return l2_normalize(np.asarray(saida, dtype=np.float32))
