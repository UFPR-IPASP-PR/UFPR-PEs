"""Refaz o 017(b): no 017 o antelopev2 nao detectou rosto em 98-99% das
imagens 112x112 dos .bin (rosto ocupa o quadro inteiro) e o fallback virou
TEMPLATE_KPS. Aqui cada crop recebe uma borda preta de PAD px antes da
deteccao (teste rapido: 196/200 detectados no CPLFW com PAD=56) e os
pontos voltam para coordenadas do crop subtraindo PAD.

Uso (de dentro de ~/pipelineV2/model-benchmark, PYTHONPATH=.):
  python 019_kprpe_kps_pad.py detectar --bins DIR --kps-dir DIR
  python 019_kprpe_kps_pad.py avaliar  --bins DIR --kps-dir DIR --out JSON
A etapa avaliar e a mesma do 017.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "kps017", AQUI / "017_kprpe_kps.py")
k017 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(k017)

PAD = 56

import faces  # noqa: E402

_detect_original = faces.FaceAligner.detect


def keypoints_com_borda(self, crop):
    grande = np.pad(crop, ((PAD, PAD), (PAD, PAD), (0, 0)))
    face = _detect_original(self, grande)
    if face is None:
        return faces.TEMPLATE_KPS.copy(), False
    return (np.asarray(face.kps, dtype=np.float32) - PAD), True


faces.FaceAligner.keypoints_of_crop = keypoints_com_borda

if __name__ == "__main__":
    print(f"deteccao com borda de {PAD}px", flush=True)
    sys.exit(k017.main())
