import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from group_diff import (COMPARISONS, MODELS, OUT, STRATA, V3, compare, load_frames,
                        nfc_upper, per_frame_hits, select)

REGIONS = {
    "NORTE": ["AC", "AP", "AM", "PA", "RO", "RR", "TO"],
    "NORDESTE": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "CENTRO-OESTE": ["DF", "GO", "MT", "MS"],
    "SUDESTE": ["ES", "MG", "RJ", "SP"],
    "SUL": ["PR", "RS", "SC"],
}
UF_REGION = {uf: r for r, ufs in REGIONS.items() for uf in ufs}
AGE_BINS = [0, 40, 50, 60, 200]
AGE_LABELS = ["<40", "40-49", "50-59", ">=60"]
SCHEMES = ("region", "gender", "age", "region+gender+age", "demo+pose")
DESCRIBE_GROUPS = ("BRANCA", "PARDA", "PRETA")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=OUT)
    p.add_argument("--queries", default=os.path.join(HERE, "data", "queries_v1val.parquet"))
    p.add_argument("--strata", default=os.path.join(OUT, "estratos_cs.npz"))
    p.add_argument("--root", default=f"{V3}/v1_eval_crops")
    p.add_argument("--catalog", default=f"{V3}/csv/politicos_PID_final.csv")
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=2048)
    return p.parse_args()


def load_demo(path):
    c = pd.read_csv(path, sep=None, engine="python", dtype=str,
                    usecols=["PID", "SG_UF", "DS_GENERO", "DT_NASCIMENTO", "ANO_ELEICAO"])
    c["region"] = c["SG_UF"].str.strip().str.upper().map(UF_REGION).fillna("OUTRO")
    c["gender"] = c["DS_GENERO"].map(nfc_upper)
    birth = pd.to_datetime(c["DT_NASCIMENTO"], format="%d/%m/%Y", errors="coerce").dt.year
    c["age"] = pd.to_numeric(c["ANO_ELEICAO"], errors="coerce") - birth
    c["age_band"] = pd.cut(c["age"], AGE_BINS, labels=AGE_LABELS, right=False).astype(str)
    return c[["PID", "region", "gender", "age", "age_band"]]


def scheme_cells(df, scheme):
    if scheme == "region":
        parts = [df["region"]]
    elif scheme == "gender":
        parts = [df["gender"]]
    elif scheme == "age":
        parts = [df["age_band"]]
    elif scheme == "region+gender+age":
        parts = [df["region"], df["gender"], df["age_band"]]
    else:
        pose = (df["yaw"] > df["yaw"].median()).map({True: "yaw_hi", False: "yaw_lo"})
        size = (df["face_h"] > df["face_h"].median()).map({True: "big", False: "small"})
        parts = [df["region"], df["gender"], df["age_band"], pose, size]
    label = parts[0].astype(str)
    for part in parts[1:]:
        label = label + "|" + part.astype(str)
    codes, uniques = pd.factorize(label)
    return df.assign(cell=codes), len(uniques)


def coverage(df, a, b):
    pair = df[df["race"].isin([a, b])]
    counts = pd.crosstab(pair["cell"], pair["race"])
    if a not in counts or b not in counts:
        return 0.0
    both = (counts[a] > 0) & (counts[b] > 0)
    return float(counts.loc[both].to_numpy().sum() / len(pair))


def boot_batch(n_cells):
    return int(max(5, min(100, 3e7 // (2500 * max(n_cells, 1)))))


def describe(frames):
    ids = frames.drop_duplicates("PID")
    ids = ids[ids["race"].isin(DESCRIBE_GROUPS)]
    print("\nquery identities by region (% within race/color group)")
    print((pd.crosstab(ids["race"], ids["region"], normalize="index") * 100).round(1).to_string())
    print("\nquery identities by gender (% within race/color group)")
    print((pd.crosstab(ids["race"], ids["gender"], normalize="index") * 100).round(1).to_string())
    print("\nage at election (identities)")
    print(ids.groupby("race")["age"].describe()[["count", "mean", "25%", "50%", "75%"]].round(1).to_string())


def region_table(df, model):
    sub = df[(df["estrato"] == "medium") & df["race"].isin(DESCRIBE_GROUPS)]
    g = sub.groupby(["region", "race"]).agg(rank1=("hit", "mean"), ids=("PID", "nunique"))
    wide = g.unstack("race")
    print(f"\n{model}: medium rank-1 by region (frame-weighted) and identities")
    print(wide.round(4).to_string())


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    frames = load_frames(args)
    demo = load_demo(args.catalog)
    frames = frames.merge(demo, on="PID", how="left", validate="many_to_one")
    describe(frames)

    rows = []
    for model in args.models:
        hits = per_frame_hits(model, args.out_dir, args.chunk)
        df = frames.merge(hits, on="key", how="inner", validate="one_to_one")
        if len(df) != len(frames):
            raise SystemExit(f"[{model}] {len(frames) - len(df)} frames without a per-frame result")
        region_table(df, model)
        print(f"\n{model}: standardized differences (pp), IC95, P(D<=0), coverage")
        for stratum in STRATA:
            base = select(df, stratum)
            for scheme in SCHEMES:
                sub, n_cells = scheme_cells(base, scheme)
                for a, b in COMPARISONS:
                    row = compare(sub, a, b, n_cells, args.boot, boot_batch(n_cells), rng)
                    row.update(model=model, stratum=stratum, scheme=scheme, n_cells=n_cells,
                               coverage=coverage(sub, a, b))
                    rows.append(row)
                    print(f"  {stratum:<7} {row['comparison']:<13} {scheme:<18} "
                          f"{100 * row['d_std']:+.2f} [{100 * row['d_std_lo']:+.2f}, {100 * row['d_std_hi']:+.2f}] "
                          f"P {row['p_std']:.3f}  cov {row['coverage']:.2f}", flush=True)

    out = pd.DataFrame(rows)
    path = os.path.join(args.out_dir, "group_diff_demo.csv")
    tmp = path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)
    print(f"\n{path}")


if __name__ == "__main__":
    main()