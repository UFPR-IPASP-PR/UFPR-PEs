import sys
import time
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

HERE = Path(__file__).resolve().parent

WEIGHTS_DIR = HERE / "weights"
CLIB_ROOT = HERE / "CLIB-FIQA"

DEFAULT_CLIP = WEIGHTS_DIR / "RN50.pt"
DEFAULT_FIQA_WEIGHTS = WEIGHTS_DIR / "CLIB-FIQA_R50.pth"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

QUALITY_LIST = ["bad", "poor", "fair", "good", "perfect"]
BLUR_LIST = ["hazy", "blurry", "clear"]
OCC_LIST = ["obstructed", "unobstructed"]
POSE_LIST = ["profile", "slight angle", "frontal"]
EXP_LIST = ["exaggerated expression", "typical expression"]
ILL_LIST = ["extreme lighting", "normal lighting"]

ATTRIBUTES = ["blur", "occlusion", "pose", "expression", "illumination"]

ANCHOR_BINS = [0.1, 0.3, 0.5, 0.7, 0.9]

TRANSFORM = T.Compose([
    T.Resize([224, 224]),
    T.ToTensor(),
    T.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711],
    ),
])


def _import_clip(clib_root):
    clib_root = str(clib_root)
    if clib_root not in sys.path:
        sys.path.insert(0, clib_root)
    from model import clip
    return clip


def _load_weights(net, weight_path, device):
    net_dict = net.state_dict()
    pretrained = torch.load(weight_path, map_location=device)
    pretrained = {k.replace("module.", ""): v for k, v in pretrained.items()}
    matched = {k: v for k, v in pretrained.items() if k in net_dict}
    net_dict.update(matched)
    net.load_state_dict(net_dict)
    return len(matched), len(pretrained)


def dist_to_score(x):
    bins = torch.tensor(ANCHOR_BINS, device=x.device)
    bins = bins.repeat(x.size(0), 1)
    return torch.sum(x * bins, dim=1)


def read_image(path):
    with Image.open(path) as img:
        return img.convert("RGB")


def prepare_image(img, preprocess=None):
    extra = {}
    if preprocess is not None:
        img, extra = preprocess(img)
    return TRANSFORM(img), extra


def load_image(path, preprocess=None):
    return prepare_image(read_image(path), preprocess)


class ClibFiqa:

    def __init__(self, clip_model=None, fiqa_weights=None, clib_root=None,
                 device="cuda", verbose=True, preprocess=None, io_workers=1):
        self.preprocess = preprocess
        self.io_workers = io_workers
        self._pool = None
        self.timings = {"io": 0.0, "infer": 0.0}
        self.clib_root = Path(clib_root or CLIB_ROOT)
        self.clip_model = Path(clip_model or DEFAULT_CLIP)
        self.fiqa_weights = Path(fiqa_weights or DEFAULT_FIQA_WEIGHTS)
        self.device = torch.device(device)

        for label, path in (("repositorio CLIB-FIQA", self.clib_root),
                            ("modelo CLIP", self.clip_model),
                            ("pesos CLIB-FIQA", self.fiqa_weights)):
            if not path.exists():
                raise FileNotFoundError(f"{label} nao encontrado em {path}")

        clip = _import_clip(self.clib_root)

        net, _ = clip.load(str(self.clip_model), device=self.device, jit=False)
        matched, total = _load_weights(net, self.fiqa_weights, self.device)
        if matched == 0:
            raise RuntimeError(
                f"nenhum peso de {self.fiqa_weights} casou com o modelo CLIP de "
                f"{self.clip_model}: confira os dois caminhos"
            )
        net.eval()
        self.net = net
        if verbose:
            parametro = next(net.parameters())
            print(f"[clib] pesos casados: {matched}/{total}; device pedido "
                  f"{self.device}, device real {parametro.device}, dtype "
                  f"{parametro.dtype}; cuda disponivel "
                  f"{torch.cuda.is_available()}", flush=True)

        texts = torch.cat([
            clip.tokenize(
                f"a photo of a {b}, {o}, and {p} face"
                f" with {e} under {l}, which is of {q} quality"
            )
            for b, o, p, e, l, q in product(
                BLUR_LIST, OCC_LIST, POSE_LIST, EXP_LIST, ILL_LIST, QUALITY_LIST
            )
        ]).to(self.device)

        with torch.no_grad():
            features = self.net.encode_text(texts)
            self.text_features = features / features.norm(dim=1, keepdim=True)
            self.logit_scale = self.net.logit_scale.exp()

    @torch.no_grad()
    def score_tensors(self, batch):
        batch = batch.to(self.device)
        features = self.net.encode_image(batch)
        features = features / features.norm(dim=1, keepdim=True)
        logits = self.logit_scale * features @ self.text_features.t()
        logits = F.softmax(logits, dim=1)
        logits = logits.view(
            -1,
            len(BLUR_LIST), len(OCC_LIST), len(POSE_LIST),
            len(EXP_LIST), len(ILL_LIST), len(QUALITY_LIST),
        )

        quality = dist_to_score(logits.sum(1).sum(1).sum(1).sum(1).sum(1))
        blur = torch.max(logits.sum(6).sum(5).sum(4).sum(3).sum(2), dim=1)[1]
        occ = torch.max(logits.sum(6).sum(5).sum(4).sum(3).sum(1), dim=1)[1]
        pose = torch.max(logits.sum(6).sum(5).sum(4).sum(2).sum(1), dim=1)[1]
        exp = torch.max(logits.sum(6).sum(5).sum(3).sum(2).sum(1), dim=1)[1]
        ill = torch.max(logits.sum(6).sum(4).sum(3).sum(2).sum(1), dim=1)[1]

        quality = quality.float().cpu().tolist()
        blur = blur.cpu().tolist()
        occ = occ.cpu().tolist()
        pose = pose.cpu().tolist()
        exp = exp.cpu().tolist()
        ill = ill.cpu().tolist()

        scores = []
        for i in range(len(quality)):
            scores.append({
                "quality_score": round(float(quality[i]), 6),
                "blur": BLUR_LIST[blur[i]],
                "occlusion": OCC_LIST[occ[i]],
                "pose": POSE_LIST[pose[i]],
                "expression": EXP_LIST[exp[i]],
                "illumination": ILL_LIST[ill[i]],
            })
        return scores

    def _ler_imagens(self, paths):
        if self.io_workers <= 1:
            return [self._ler_uma(p) for p in paths]
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=self.io_workers)
        return list(self._pool.map(self._ler_uma, paths))

    @staticmethod
    def _ler_uma(path):
        try:
            return read_image(path), None
        except Exception as e:
            return None, str(e)

    def score_paths(self, paths):
        tensors = []
        valid = []
        extras = []
        failures = []
        inicio = time.perf_counter()
        for path, (img, erro) in zip(paths, self._ler_imagens(paths)):
            if erro is not None:
                failures.append((path, erro))
                continue
            try:
                tensor, extra = prepare_image(img, self.preprocess)
                tensors.append(tensor)
                valid.append(path)
                extras.append(extra)
            except Exception as e:
                failures.append((path, str(e)))
        marca_io = time.perf_counter()

        results = []
        if tensors:
            batch = torch.stack(tensors)
            for path, extra, score in zip(valid, extras,
                                          self.score_tensors(batch)):
                results.append((path, {"status": "ok", **extra, **score}))
        for path, message in failures:
            results.append((path, {"status": "error", "message": message}))
        fim = time.perf_counter()
        self.timings = {"io": marca_io - inicio, "infer": fim - marca_io}
        return results
