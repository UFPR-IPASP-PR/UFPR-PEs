import numpy as np
from PIL import Image

CROP_SIZE = 112
ORT_THREADS = 4


def limitar_threads_ort(intra):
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
            super().__init__(model_path, sess_options=so, **kwargs)

    ort.InferenceSession = SessaoEnxuta
    ort._threads_limitados = intra


class FaceAligner:

    def __init__(self, gpu_id, det_size, det_thresh=0.5, verbose=True,
                 ort_threads=ORT_THREADS, arena_enxuta=False):
        limitar_threads_ort(ort_threads)
        from insightface.app import FaceAnalysis
        from insightface.utils.face_align import norm_crop

        self.norm_crop = norm_crop
        if gpu_id < 0:
            providers = ["CPUExecutionProvider"]
        else:
            cuda_opts = {"device_id": gpu_id,
                         "cudnn_conv_algo_search": "HEURISTIC"}
            if arena_enxuta:
                cuda_opts["arena_extend_strategy"] = "kSameAsRequested"
            providers = [("CUDAExecutionProvider", cuda_opts),
                         "CPUExecutionProvider"]
        self.app = FaceAnalysis(
            name="antelopev2",
            allowed_modules=["detection"],
            providers=providers,
        )
        self.app.prepare(ctx_id=gpu_id, det_size=(det_size, det_size),
                         det_thresh=det_thresh)
        if verbose:
            print(f"[align] antelopev2 detection, det_size={det_size}, "
                  f"det_thresh={det_thresh}, gpu={gpu_id}, "
                  f"ort_threads={ort_threads}, arena_enxuta={arena_enxuta}",
                  flush=True)

    def __call__(self, image):
        bgr = np.asarray(image)[:, :, ::-1]
        faces = self.app.get(bgr)
        if not faces:
            return image, {"aligned": False}

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                                        * (f.bbox[3] - f.bbox[1]))
        crop = self.norm_crop(bgr, face.kps, image_size=CROP_SIZE)
        return Image.fromarray(crop[:, :, ::-1]), {"aligned": True}
