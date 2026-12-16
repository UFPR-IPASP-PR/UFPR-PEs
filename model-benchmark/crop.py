import argparse
import multiprocessing as mp
import os
import re
import sys

import cv2
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
DATA = os.path.join(HERE, "data")
KPS_COLS = [f"kps{k}_{a}" for k in range(5) for a in ("x", "y")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gallery-dir", default=f"{V3}/image_gallery")
    p.add_argument("--out-dir", default=f"{V3}/image_gallery_aligned112")
    p.add_argument("--parts-dir", default=os.path.join(DATA, "gallery_aligned112_parts"))
    p.add_argument("--index-out", default=os.path.join(DATA, "gallery_aligned112_index.csv"))
    p.add_argument("--queries", default=os.path.join(DATA, "queries_v1val.parquet"))
    p.add_argument("--pid-regex", default=r"^(\d+)")
    p.add_argument("--chunk", type=int, default=600)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--det-size", type=int, default=640)
    return p.parse_args()


def part_path(parts_dir, k):
    return os.path.join(parts_dir, f"chunk_{k:05d}.csv")


def align_chunk(task):
    k, files, out_dir, gpu, det_size = task
    from faces import FaceAligner, read_rgb

    aligner = FaceAligner(gpu=gpu, det_size=det_size, verbose=False)
    rows = []
    for pid, src in files:
        row = {"PID": pid, "src": src, "crop_path": None, "status": "ok", **dict.fromkeys(KPS_COLS)}
        try:
            crop, kps = aligner.align(read_rgb(src))
        except Exception as e:
            row["status"] = f"error: {e}"
            rows.append(row)
            continue
        if crop is None:
            row["status"] = "no_face"
            rows.append(row)
            continue
        dst = os.path.join(out_dir, f"{pid}.png")
        tmp = dst[:-4] + ".tmp.png"
        if not cv2.imwrite(tmp, crop[:, :, ::-1]):
            row["status"] = "write_failed"
            rows.append(row)
            continue
        os.replace(tmp, dst)
        row["crop_path"] = dst
        row.update(zip(KPS_COLS, kps.reshape(-1).tolist()))
        rows.append(row)
    return k, rows


def atomic_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.parts_dir, exist_ok=True)

    rx = re.compile(args.pid_regex)
    files = []
    for name in sorted(os.listdir(args.gallery_dir)):
        m = rx.match(name)
        if m:
            files.append((m.group(1), os.path.join(args.gallery_dir, name)))
    n_pids = len({pid for pid, _ in files})
    if n_pids != len(files):
        print(f"WARNING: {len(files)} files but {n_pids} unique PIDs", flush=True)

    chunks = [files[i:i + args.chunk] for i in range(0, len(files), args.chunk)]
    todo = [(k, c, args.out_dir, args.gpu, args.det_size)
            for k, c in enumerate(chunks) if not os.path.isfile(part_path(args.parts_dir, k))]
    print(f"{len(files)} portraits | {len(chunks)} chunks | {len(todo)} pending", flush=True)

    ctx = mp.get_context("spawn")
    with ctx.Pool(1, maxtasksperchild=1) as pool:
        for i, (k, rows) in enumerate(pool.imap(align_chunk, todo), 1):
            atomic_csv(pd.DataFrame(rows), part_path(args.parts_dir, k))
            print(f"{i}/{len(todo)} chunks", flush=True)

    parts = [pd.read_csv(part_path(args.parts_dir, k), dtype={"PID": str}) for k in range(len(chunks))]
    index = pd.concat(parts, ignore_index=True)
    atomic_csv(index, args.index_out)

    print("\nstatus:")
    print(index["status"].value_counts().to_string())
    failed = set(index.loc[index["status"] != "ok", "PID"])
    if os.path.isfile(args.queries):
        query_pids = set(pd.read_parquet(args.queries, columns=["PID"])["PID"])
        print("\nquery PIDs without gallery crop:", len(failed & query_pids))
        print("query PIDs missing from gallery dir:", len(query_pids - set(index["PID"])))


if __name__ == "__main__":
    main()