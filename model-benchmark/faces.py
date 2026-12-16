import numpy as np

from base import CROP_SIZE

ORT_THREADS = 4
CROP_PAD = 56

TEMPLATE_KPS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def limit_ort_threads(intra=ORT_THREADS):
    import onnxruntime as ort
    if getattr(ort, "_threads_limitados", None) == intra:
        return
    base = getattr(ort, "_sessao_original", None) or ort.InferenceSession
    ort._sessao_original = base

    class SessaoEnxuta(base):
        def __init__(self, model_path, sess_options=None, **kwargs):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads = intra
            so.inter_op_num_threads = 1
            so.enable_cpu_mem_arena = False
            so.enable_mem_pattern = False
            super().__init__(model_path, sess_options=so, **kwargs)

    ort.InferenceSession = SessaoEnxuta
    ort._threads_limitados = intra


def read_rgb(path):
    import cv2
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"imagem ilegivel: {path}")
    return bgr[:, :, ::-1].copy()


class FaceAligner:
    def __init__(self, gpu=0, det_size=640, det_thresh=0.5, verbose=True,
                 ort_threads=ORT_THREADS):
        limit_ort_threads(ort_threads)
        from insightface.app import FaceAnalysis
        from insightface.utils import face_align

        self.face_align = face_align
        if gpu < 0:
            providers = ["CPUExecutionProvider"]
        else:
            providers = [("CUDAExecutionProvider",
                          {"device_id": gpu,
                           "cudnn_conv_algo_search": "HEURISTIC"}),
                         "CPUExecutionProvider"]
        self.app = FaceAnalysis(name="antelopev2",
                                allowed_modules=["detection"],
                                providers=providers)
        self.app.prepare(ctx_id=gpu, det_size=(det_size, det_size),
                         det_thresh=det_thresh)
        if verbose:
            print(f"[align] antelopev2 detection, det_size={det_size}, "
                  f"det_thresh={det_thresh}, gpu={gpu}", flush=True)

    def detect(self, rgb):
        faces = self.app.get(rgb[:, :, ::-1].copy())
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                                        * (f.bbox[3] - f.bbox[1]))

    def align(self, rgb):
        import cv2
        face = self.detect(rgb)
        if face is None:
            return None, None
        matriz = self.face_align.estimate_norm(face.kps, image_size=CROP_SIZE)
        crop = cv2.warpAffine(rgb, matriz, (CROP_SIZE, CROP_SIZE),
                              borderValue=0.0)
        kps = np.asarray(face.kps, dtype=np.float32)
        kps = kps @ matriz[:, :2].T + matriz[:, 2]
        return crop, kps.astype(np.float32)

    def keypoints_of_crop(self, crop):
        # Num crop ja alinhado o rosto ocupa o quadro inteiro e o SCRFD quase
        # nunca detecta (checks/017: 0,2-1,6% nos .bin 112x112, o resto caia
        # no template). Com borda preta de CROP_PAD px detecta 98-100%
        # (checks/019). Os pontos voltam para coordenadas do crop.
        grande = np.pad(crop, ((CROP_PAD, CROP_PAD), (CROP_PAD, CROP_PAD),
                               (0, 0)))
        face = self.detect(grande)
        if face is None:
            return TEMPLATE_KPS.copy(), False
        return np.asarray(face.kps, dtype=np.float32) - CROP_PAD, True