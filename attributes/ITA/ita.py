import numpy as np

CROP_SIZE = 112

PATCHES = {
    "forehead": (18, 36, 38, 74),
    "cheek_left": (58, 76, 20, 40),
    "cheek_right": (58, 76, 72, 92),
}

CR_MIN, CR_MAX = 136, 195
CB_MIN, CB_MAX = 77, 135
MAD_K = 3.0

# BRANCA
# PARDA
# PRETA
# INDIGENA
# AMARELA

BANDS = [
    (55.0, "very_light"),
    (41.0, "light"),
    (28.0, "intermediate_light"),
    (10.0, "intermediate"),
    (-30.0, "dark"),
]
DARKEST_BAND = "very_dark"

MIN_SKIN_PIXELS = 200
MIN_KEPT_FRACTION = 0.5
MIN_PATCH_PIXELS = 20

_XYZ_FROM_RGB = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_D65 = np.array([0.95047, 1.0, 1.08883])

from scipy.ndimage import gaussian_filter

ILLUM_SIGMA = 20.0

_RGB_FROM_XYZ = np.linalg.inv(_XYZ_FROM_RGB)


def lab_to_srgb(lab):
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    delta = 6.0 / 29.0
    finv = lambda t: np.where(t > delta, t ** 3, 3 * delta ** 2 * (t - 4.0 / 29.0))
    xyz = np.stack([finv(fx), finv(fy), finv(fz)], axis=-1) * _D65
    linear = xyz @ _RGB_FROM_XYZ.T
    srgb = np.where(linear <= 0.0031308, linear * 12.92,
                    1.055 * np.maximum(linear, 0.0) ** (1 / 2.4) - 0.055)
    return np.clip(srgb * 255.0, 0, 255).astype(np.uint8)


def normalize_illumination(crop, sigma=ILLUM_SIGMA):
    arr = np.asarray(crop, dtype=np.uint8)
    altura, largura = arr.shape[:2]
    lab = srgb_to_lab(arr.reshape(-1, 3)).reshape(altura, largura, 3)
    lightness = lab[:, :, 0]
    rampa = gaussian_filter(lightness, sigma=sigma, mode="nearest")
    lab[:, :, 0] = np.clip(lightness - rampa + lightness.mean(), 0.0, 100.0)
    from PIL import Image
    return Image.fromarray(lab_to_srgb(lab))


def srgb_to_lab(rgb):
    rgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92,
                      ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _XYZ_FROM_RGB.T / _D65
    delta = 6.0 / 29.0
    f = np.where(xyz > delta ** 3, np.cbrt(xyz),
                 xyz / (3 * delta ** 2) + 4.0 / 29.0)
    return np.stack([
        116.0 * f[:, 1] - 16.0,
        500.0 * (f[:, 0] - f[:, 1]),
        200.0 * (f[:, 1] - f[:, 2]),
    ], axis=1)


def skin_gate_ycbcr(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return ((cr >= CR_MIN) & (cr <= CR_MAX)
            & (cb >= CB_MIN) & (cb <= CB_MAX))


def trim_outliers(lab):
    lightness = lab[:, 0]
    mediana = np.median(lightness)
    mad = np.median(np.abs(lightness - mediana))
    if mad == 0:
        return np.ones(len(lightness), dtype=bool)
    return np.abs(lightness - mediana) <= MAD_K * 1.4826 * mad


def ita_from_lab(lightness, yellow_blue):
    if yellow_blue == 0:
        return None
    return float(np.degrees(np.arctan((lightness - 50.0) / yellow_blue)))


def ita_of(lab):
    return ita_from_lab(float(np.median(lab[:, 0])), float(np.median(lab[:, 2])))


def band_of(ita):
    for limite, nome in BANDS:
        if ita > limite:
            return nome
    return DARKEST_BAND


def selection_mask(crop):
    arr = np.asarray(crop, dtype=np.uint8)
    mask = np.zeros(arr.shape[:2], dtype=bool)
    for y0, y1, x0, x1 in PATCHES.values():
        bloco = arr[y0:y1, x0:x1].reshape(-1, 3)
        aprovados = skin_gate_ycbcr(bloco)
        if aprovados.sum() >= MIN_PATCH_PIXELS:
            lab = srgb_to_lab(bloco[aprovados])
            indices = np.flatnonzero(aprovados)[trim_outliers(lab)]
            aprovados = np.zeros(len(bloco), dtype=bool)
            aprovados[indices] = True
        mask[y0:y1, x0:x1] = aprovados.reshape(y1 - y0, x1 - x0)
    return mask


def patch_measurements(crop):
    arr = np.asarray(crop, dtype=np.uint8)
    mask = selection_mask(crop)
    por_patch = {}
    labs = []
    area = 0
    for nome, (y0, y1, x0, x1) in PATCHES.items():
        recorte = mask[y0:y1, x0:x1]
        area += recorte.size
        pixels = arr[y0:y1, x0:x1][recorte]
        if len(pixels) < MIN_PATCH_PIXELS:
            por_patch[nome] = {"pixels": int(len(pixels)), "ita": None}
            continue
        lab = srgb_to_lab(pixels)
        labs.append(lab)
        ita = ita_of(lab)
        por_patch[nome] = {"pixels": int(len(pixels)),
                           "ita": None if ita is None else round(ita, 2)}
    return labs, por_patch, area


def measure(crop, normalize=False):
    if normalize:
        crop = normalize_illumination(crop)
    labs, por_patch, area = patch_measurements(crop)
    total = sum(int(v["pixels"]) for v in por_patch.values())
    fracao = total / area if area else 0.0
    base = {"skin_pixels": total,
            "kept_fraction": round(fracao, 4),
            "patches": por_patch}

    if not labs or total < MIN_SKIN_PIXELS:
        return {"status": "poucos_pixels", **base}
    if fracao < MIN_KEPT_FRACTION:
        return {"status": "filtro_agressivo", **base}

    lab = np.concatenate(labs)
    ita = ita_of(lab)
    if ita is None:
        return {"status": "b_zero", **base}

    valores = [v["ita"] for v in por_patch.values() if v["ita"] is not None]
    por_pixel = np.degrees(np.arctan(
        (lab[:, 0] - 50.0) / np.where(lab[:, 2] == 0, np.nan, lab[:, 2])))

    return {
        "status": "ok",
        "ita": round(ita, 4),
        "band": band_of(ita),
        "L": round(float(np.median(lab[:, 0])), 4),
        "b": round(float(np.median(lab[:, 2])), 4),
        "ita_spread": round(max(valores) - min(valores), 2),
        "L_spread": None if (_ls := _l_spread(por_patch, float(np.median(lab[:, 2])))) is None else round(_ls, 2),
        "ita_iqr": round(float(np.nanpercentile(por_pixel, 75) - np.nanpercentile(por_pixel, 25)), 4),
        **base,
    }


def _l_spread(por_patch, b_mediano):
    if abs(b_mediano) < 1.0:
        return None
    valores = [50.0 + b_mediano * np.tan(np.radians(v["ita"]))
               for v in por_patch.values()
               if v["ita"] is not None and abs(v["ita"]) < 85]
    return float(max(valores) - min(valores)) if len(valores) >= 2 else None