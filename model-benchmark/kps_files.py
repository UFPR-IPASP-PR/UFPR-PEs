import argparse
import os

import numpy as np
import pandas as pd
from insightface.utils import face_align

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LM_COLS = [f"lm{k}_{a}" for k in range(5) for a in ("x", "y")]
KPS_COLS = [f"kps{k}_{a}" for k in range(5) for a in ("x", "y")]
CROP_SIZE = 112
TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--queries", default=os.path.join(DATA, "queries_v1val.parquet"))
    p.add_argument("--gallery-index", default=os.path.join(DATA, "gallery_aligned112_index.csv"))
    p.add_argument("--out-queries", default=os.path.join(DATA, "kps_queries_v1val.csv"))
    p.add_argument("--out-gallery", default=os.path.join(DATA, "kps_gallery_aligned112.csv"))
    return p.parse_args()


def to_crop_coords(lms):
    m = face_align.estimate_norm(lms, image_size=CROP_SIZE)
    return lms @ m[:, :2].T + m[:, 2]


def atomic_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def report(name, kps):
    dev = np.linalg.norm(kps.reshape(-1, 5, 2) - TEMPLATE[None], axis=2)
    print(f"{name}: {len(kps)} rows | mean distance to template (px) per point:",
          np.round(dev.mean(0), 2), "| p99 max:", round(float(np.percentile(dev.max(1), 99)), 2))


def main():
    args = parse_args()

    q = pd.read_parquet(args.queries)
    q = q[q["crop_path"].notna()]
    lms = q[LM_COLS].to_numpy(np.float32).reshape(-1, 5, 2)
    kps = np.stack([to_crop_coords(x) for x in lms]).reshape(-1, 10)
    out_q = pd.DataFrame(kps, columns=KPS_COLS)
    out_q.insert(0, "path", q["crop_path"].to_numpy())
    atomic_csv(out_q, args.out_queries)
    report("queries", kps)

    g = pd.read_csv(args.gallery_index, dtype={"PID": str})
    g = g[g["status"] == "ok"]
    out_g = g[["crop_path"] + KPS_COLS].rename(columns={"crop_path": "path"})
    atomic_csv(out_g, args.out_gallery)
    report("gallery", out_g[KPS_COLS].to_numpy(np.float32))


if __name__ == "__main__":
    main()