import argparse
import os
import sys
import unicodedata

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from evaluate import carregar_par, varrer

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
OUT = os.path.join(HERE, "output_v1val")
LM_COLS = [f"lm{k}_{a}" for k in range(5) for a in ("x", "y")]
MODELS = ("adaface", "lvface", "kprpe")
COMPARISONS = (("BRANCA", "PARDA"), ("BRANCA", "PRETA"))
STRATA = ("medium", "hard", "all")
DESCRIBE_GROUPS = ("BRANCA", "PARDA", "PRETA")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=OUT)
    p.add_argument("--queries", default=os.path.join(HERE, "data", "queries_v1val.parquet"))
    p.add_argument("--strata", default=os.path.join(OUT, "estratos_cs.npz"))
    p.add_argument("--root", default=f"{V3}/v1_eval_crops")
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--boot-batch", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=2048)
    return p.parse_args()


def nfc_upper(value):
    if not isinstance(value, str):
        return "SEM ROTULO"
    return unicodedata.normalize("NFC", value).strip().upper()


def per_frame_hits(model, out_dir, chunk):
    cache = os.path.join(out_dir, f"perframe_{model}.npz")
    if os.path.isfile(cache):
        d = np.load(cache)
        return pd.DataFrame({"key": d["keys"].astype(str), "hit": d["hit"]})
    print(f"[{model}] computing per-frame ranks", flush=True)
    _, g_emb, _, f_keys, f_emb, _, manter, propria = carregar_par(
        os.path.join(out_dir, f"{model}_gallery.npz"),
        os.path.join(out_dir, f"{model}_frames.npz"))
    _, rank, _ = varrer(f_emb[manter], g_emb, propria, chunk)
    keys = np.array([f_keys[i] for i in manter], dtype=np.str_)
    hit = rank == 1
    tmp = os.path.join(out_dir, f"perframe_{model}.tmp.npz")
    np.savez(tmp, keys=keys, hit=hit)
    os.replace(tmp, cache)
    return pd.DataFrame({"key": keys.astype(str), "hit": hit})


def load_frames(args):
    cols = ["PID", "crop_path", "DS_COR_RACA", "y1", "y2"] + LM_COLS
    q = pd.read_parquet(args.queries, columns=cols)
    q["key"] = [os.path.relpath(p, args.root) for p in q["crop_path"]]
    q["race"] = q["DS_COR_RACA"].map(nfc_upper)
    lm = q[LM_COLS].to_numpy(np.float64).reshape(-1, 5, 2)
    left, right, nose = lm[:, 0], lm[:, 1], lm[:, 2]
    axis = right - left
    mid = (left + right) / 2
    q["yaw"] = np.abs(((nose - mid) * axis).sum(1) / np.maximum((axis * axis).sum(1), 1e-9))
    q["face_h"] = q["y2"] - q["y1"]
    s = np.load(args.strata)
    st = pd.DataFrame({"key": s["keys"].astype(str), "estrato": s["estrato"].astype(str)})
    df = q.merge(st, on="key", how="inner", validate="one_to_one")
    if len(df) != len(st):
        raise SystemExit(f"{len(st) - len(df)} strata keys not found in the query index")
    return df[["key", "PID", "race", "yaw", "face_h", "estrato"]]


def select(df, stratum):
    return df if stratum == "all" else df[df["estrato"] == stratum]


def describe(frames):
    print("\npose and face size by group (yaw proxy: 0 = frontal; face_h in frame pixels)")
    for stratum in STRATA:
        sub = select(frames, stratum)
        print(f"\n{stratum}")
        for g in DESCRIBE_GROUPS:
            s = sub[sub["race"] == g]
            print(f"  {g:<7} frames {len(s):>7}  yaw median {s['yaw'].median():.3f}  "
                  f"p75 {s['yaw'].quantile(0.75):.3f}  face_h median {s['face_h'].median():.0f}px")


def add_cells(df):
    pose = pd.qcut(df["yaw"], 4, labels=False, duplicates="drop").to_numpy()
    size = pd.qcut(df["face_h"], 4, labels=False, duplicates="drop").to_numpy()
    n_size = int(size.max()) + 1
    df = df.assign(cell=(pose * n_size + size).astype(int))
    return df, int(df["cell"].max()) + 1


def per_identity(df, n_cells):
    _, inv = np.unique(df["PID"].to_numpy(), return_inverse=True)
    n = int(inv.max()) + 1
    cells = df["cell"].to_numpy()
    hits = np.zeros((n, n_cells))
    tots = np.zeros((n, n_cells))
    np.add.at(hits, (inv, cells), df["hit"].to_numpy(np.float64))
    np.add.at(tots, (inv, cells), 1.0)
    return hits, tots


def summarize(h, t):
    hs, ts = h.sum(-2), t.sum(-2)
    frame = hs.sum(-1) / ts.sum(-1)
    ident = (h.sum(-1) / t.sum(-1)).mean(-1)
    rate = np.where(ts > 0, hs / np.maximum(ts, 1), np.nan)
    return frame, ident, rate


def std_diff(rate_a, rate_b, weights):
    ok = ~(np.isnan(rate_a) | np.isnan(rate_b))
    w = weights * ok
    return (np.where(ok, rate_a - rate_b, 0.0) * w).sum(-1) / w.sum(-1)


def bootstrap(h, t, boot, batch, rng):
    frames, idents, rates = [], [], []
    done = 0
    while done < boot:
        b = min(batch, boot - done)
        idx = rng.integers(0, len(h), size=(b, len(h)))
        f, i, r = summarize(h[idx], t[idx])
        frames.append(f)
        idents.append(i)
        rates.append(r)
        done += b
    return np.concatenate(frames), np.concatenate(idents), np.concatenate(rates)


def interval(values):
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def compare(df, a, b, n_cells, boot, batch, rng):
    pair = df[df["race"].isin([a, b])]
    weights = np.bincount(pair["cell"].to_numpy(), minlength=n_cells) / len(pair)
    point, boots, sizes = {}, {}, {}
    for g in (a, b):
        sub = pair[pair["race"] == g]
        h, t = per_identity(sub, n_cells)
        point[g] = summarize(h, t)
        boots[g] = bootstrap(h, t, boot, batch, rng)
        sizes[g] = (len(h), len(sub))
    row = {"comparison": f"{a}-{b}", "ids_a": sizes[a][0], "frames_a": sizes[a][1],
           "ids_b": sizes[b][0], "frames_b": sizes[b][1],
           "rank1_a": point[a][0], "rank1_b": point[b][0]}
    for k, name in ((0, "frame"), (1, "ident")):
        d = boots[a][k] - boots[b][k]
        row[f"d_{name}"] = point[a][k] - point[b][k]
        row[f"d_{name}_lo"], row[f"d_{name}_hi"] = interval(d)
        row[f"p_{name}"] = float(np.mean(d <= 0))
    d = std_diff(boots[a][2], boots[b][2], weights)
    row["d_std"] = float(std_diff(point[a][2], point[b][2], weights))
    row["d_std_lo"], row["d_std_hi"] = interval(d)
    row["p_std"] = float(np.mean(d <= 0))
    return row


def print_row(r):
    print(f"{r['model']:<8} {r['stratum']:<7} {r['comparison']:<13} "
          f"rA {r['rank1_a']:.4f} rB {r['rank1_b']:.4f} | "
          f"frame {r['d_frame']:+.4f} [{r['d_frame_lo']:+.4f}, {r['d_frame_hi']:+.4f}] P {r['p_frame']:.3f} | "
          f"ident {r['d_ident']:+.4f} [{r['d_ident_lo']:+.4f}, {r['d_ident_hi']:+.4f}] P {r['p_ident']:.3f} | "
          f"pose+size {r['d_std']:+.4f} [{r['d_std_lo']:+.4f}, {r['d_std_hi']:+.4f}] P {r['p_std']:.3f}",
          flush=True)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    frames = load_frames(args)
    describe(frames)

    rows = []
    for model in args.models:
        hits = per_frame_hits(model, args.out_dir, args.chunk)
        df = frames.merge(hits, on="key", how="inner", validate="one_to_one")
        if len(df) != len(frames):
            raise SystemExit(f"[{model}] {len(frames) - len(df)} frames without a per-frame result")
        print(f"\n{model}")
        for stratum in STRATA:
            sub, n_cells = add_cells(select(df, stratum))
            for a, b in COMPARISONS:
                row = compare(sub, a, b, n_cells, args.boot, args.boot_batch, rng)
                row.update(model=model, stratum=stratum)
                rows.append(row)
                print_row(row)

    out = pd.DataFrame(rows)
    path = os.path.join(args.out_dir, "group_diff_analysis.csv")
    tmp = path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)
    print(f"\n{path}")


if __name__ == "__main__":
    main()