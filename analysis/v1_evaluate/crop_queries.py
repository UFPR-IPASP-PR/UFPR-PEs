import argparse
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from insightface.utils import face_align

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
DATA = os.path.expanduser("~/pipelineV2/model-benchmark/data")
LM_COLS = [f"lm{k}_{a}" for k in range(5) for a in ("x", "y")]
CROP_SIZE = 112


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v1val")
    p.add_argument("--index", default="",
                   help="default: <out-dir>/queries_<tag>_index.parquet")
    p.add_argument("--frames-root", default=f"{V3}/dataset_v1")
    p.add_argument("--crops-root", default=f"{V3}/v1_eval_crops")
    p.add_argument("--out-dir", default=DATA)
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def crop_name(frame, bbox_idx):
    return f"{os.path.splitext(frame)[0]}_b{bbox_idx}.png"


def process_video(task):
    pid, vid, rows, frames_root, crops_root = task
    out_dir = os.path.join(crops_root, pid, vid)
    os.makedirs(out_dir, exist_ok=True)
    results = []
    cached_frame = None
    cached_img = None
    for r in rows:
        dst = os.path.join(out_dir, crop_name(r["FRAME"], r["BBOX_IDX"]))
        if os.path.isfile(dst):
            results.append((r["row_id"], dst, "exists"))
            continue
        if r["FRAME"] != cached_frame:
            cached_img = cv2.imread(os.path.join(frames_root, pid, vid, r["FRAME"]), cv2.IMREAD_COLOR)
            cached_frame = r["FRAME"]
        if cached_img is None:
            results.append((r["row_id"], None, "unreadable_frame"))
            continue
        lms = np.array([r[c] for c in LM_COLS], dtype=np.float32).reshape(5, 2)
        crop = face_align.norm_crop(cached_img, lms, image_size=CROP_SIZE)
        tmp = dst[:-4] + ".tmp.png"
        if not cv2.imwrite(tmp, crop):
            results.append((r["row_id"], None, "write_failed"))
            continue
        os.replace(tmp, dst)
        results.append((r["row_id"], dst, "written"))
    return results


def atomic_write(df, path):
    tmp = path + ".tmp"
    if path.endswith(".parquet"):
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, header=False)
    os.replace(tmp, path)


def main():
    args = parse_args()
    q = pd.read_parquet(args.index or os.path.join(args.out_dir, f"queries_{args.tag}_index.parquet"))
    q = q[q["status"] == "ok"].sort_values(["PID", "VIDEO_ID", "FRAME", "BBOX_IDX"]).reset_index(drop=True)
    q["row_id"] = q.index

    cols = ["row_id", "FRAME", "BBOX_IDX"] + LM_COLS
    tasks = [
        (pid, vid, g[cols].to_dict("records"), args.frames_root, args.crops_root)
        for (pid, vid), g in q.groupby(["PID", "VIDEO_ID"], sort=False)
    ]

    crop_path = [None] * len(q)
    crop_status = [None] * len(q)
    with Pool(args.workers) as pool:
        for i, results in enumerate(pool.imap_unordered(process_video, tasks, chunksize=4), 1):
            for row_id, path, status in results:
                crop_path[row_id] = path
                crop_status[row_id] = status
            if i % 500 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} videos", flush=True)

    q["crop_path"] = crop_path
    q["crop_status"] = crop_status
    q = q.drop(columns=["row_id"])

    atomic_write(q, os.path.join(args.out_dir, f"queries_{args.tag}.parquet"))
    good = q[q["crop_path"].notna()]
    atomic_write(good[["crop_path"]], os.path.join(args.out_dir, f"queries_{args.tag}_crops.txt"))
    rel = good["crop_path"].map(lambda p: os.path.relpath(p, args.crops_root)).to_frame()
    atomic_write(rel, os.path.join(args.out_dir, f"queries_{args.tag}_crops_rel.txt"))

    print("\ncrop status:")
    print(q["crop_status"].value_counts().to_string())
    print("\nusable crops:", len(good), "| PIDs:", good["PID"].nunique(), "| videos:", good["VIDEO_ID"].nunique())


if __name__ == "__main__":
    main()