import argparse
import os
import sys
import unicodedata

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from evaluate import amostrar_impostores, auc_eer, carregar_par, pid_do_frame

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
OUT = os.path.join(HERE, "output_v1val")
MODELS = ("adaface", "lvface", "kprpe")
GROUPS = ("BRANCA", "PARDA", "PRETA", "AMARELA", "INDÍGENA")
STRATA = ("medium", "hard", "all")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=OUT)
    p.add_argument("--strata", default=os.path.join(OUT, "estratos_cs.npz"))
    p.add_argument("--catalog", default=f"{V3}/csv/politicos_PID_final.csv")
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--fmr", type=float, nargs="+", default=[1e-3, 1e-4])
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=2048)
    return p.parse_args()


def norm(value):
    if not isinstance(value, str) or not value.strip():
        return "SEM ROTULO"
    return unicodedata.normalize("NFC", value).strip().upper()


def load_catalog(path):
    c = pd.read_csv(path, sep=None, engine="python", dtype=str,
                    usecols=["PID", "DS_COR_RACA", "DS_GENERO"])
    race = dict(zip(c["PID"].str.strip(), c["DS_COR_RACA"].map(norm)))
    gender = dict(zip(c["PID"].str.strip(), c["DS_GENERO"].map(norm)))
    return race, gender


def sample_from_pools(own, labels, pools, k, rng):
    out = np.full((len(own), k), -1, np.int64)
    for lab in np.unique(labels):
        rows = np.flatnonzero(labels == lab)
        pool = pools.get(lab)
        if pool is None or len(pool) < 2:
            continue
        choice = pool[rng.integers(0, len(pool), size=(len(rows), k))]
        collision = choice == own[rows, None]
        while collision.any():
            choice[collision] = pool[rng.integers(0, len(pool), size=int(collision.sum()))]
            collision = choice == own[rows, None]
        out[rows] = choice
    return out


def score(emb, g_emb, choice, chunk):
    out = np.full(choice.shape, np.nan, np.float32)
    for i in range(0, len(emb), chunk):
        c = choice[i:i + chunk]
        valid = c[:, 0] >= 0
        if valid.any():
            block = out[i:i + chunk]
            block[valid] = np.einsum("ij,ikj->ik", emb[i:i + chunk][valid], g_emb[c[valid]])
    return out


def ratio_ci(pids, num, den, boot, rng):
    _, inv = np.unique(pids, return_inverse=True)
    n = np.bincount(inv, weights=num)
    d = np.bincount(inv, weights=den)
    if len(n) < 2 or d.sum() == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(n), size=(boot, len(n)))
    r = n[idx].sum(1) / np.maximum(d[idx].sum(1), 1e-12)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def exceed(imp, t):
    valid = ~np.isnan(imp)
    return ((imp >= t) & valid).sum(1).astype(np.float64), valid.sum(1).astype(np.float64)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    race, gender = load_catalog(args.catalog)
    with np.load(args.strata, allow_pickle=False) as data:
        strata = dict(zip((str(k) for k in data["keys"]), (str(v) for v in data["estrato"])))

    rows = []
    for model in args.models:
        print(f"\n[{model}] loading embeddings", flush=True)
        g_keys, g_emb, _, f_keys, f_emb, _, manter, propria = carregar_par(
            os.path.join(args.out_dir, f"{model}_gallery.npz"),
            os.path.join(args.out_dir, f"{model}_frames.npz"))
        keys = [str(f_keys[i]) for i in manter]
        emb = f_emb[manter]
        pids = np.array([pid_do_frame(k) for k in keys])
        estrato = np.array([strata.get(k, "missing") for k in keys])
        if (estrato == "missing").any():
            raise SystemExit(f"[{model}] {(estrato == 'missing').sum()} frames without stratum")

        s_own = np.einsum("ij,ij->i", emb, g_emb[propria])
        imp_rand = amostrar_impostores(emb, g_emb, propria, args.k, args.seed, args.chunk)
        thresholds = {f: float(np.quantile(imp_rand, 1.0 - f)) for f in args.fmr}
        print(f"[{model}] global thresholds: " +
              ", ".join(f"FMR {f:.0e} -> {t:.4f}" for f, t in thresholds.items()), flush=True)

        race_g = np.array([race.get(str(p).strip(), "SEM ROTULO") for p in g_keys])
        gender_g = np.array([gender.get(str(p).strip(), "SEM ROTULO") for p in g_keys])
        race_f = np.array([race.get(p, "SEM ROTULO") for p in pids])
        gender_f = np.array([gender.get(p, "SEM ROTULO") for p in pids])

        pools_race = {lab: np.flatnonzero(race_g == lab) for lab in np.unique(race_g)}
        rg_g = np.char.add(np.char.add(race_g, "|"), gender_g)
        rg_f = np.char.add(np.char.add(race_f, "|"), gender_f)
        pools_rg = {lab: np.flatnonzero(rg_g == lab) for lab in np.unique(rg_g)}

        imp_same = score(emb, g_emb, sample_from_pools(propria, race_f, pools_race, args.k, rng), args.chunk)
        imp_rg = score(emb, g_emb, sample_from_pools(propria, rg_f, pools_rg, args.k, rng), args.chunk)

        print(f"\n{model}")
        for stratum in STRATA:
            in_stratum = np.ones(len(keys), bool) if stratum == "all" else estrato == stratum
            for group in GROUPS:
                sel = in_stratum & (race_f == group)
                if not sel.any():
                    continue
                p = pids[sel]
                same = imp_same[sel]
                auc, eer = auc_eer(s_own[sel], same[~np.isnan(same)])
                for f, t in thresholds.items():
                    miss = (s_own[sel] < t).astype(np.float64)
                    ones = np.ones(sel.sum())
                    n_r, d_r = exceed(imp_rand[sel], t)
                    n_s, d_s = exceed(same, t)
                    n_g, d_g = exceed(imp_rg[sel], t)
                    row = {
                        "model": model, "stratum": stratum, "group": group, "fmr_target": f,
                        "threshold": t, "ids": int(len(np.unique(p))), "frames": int(sel.sum()),
                        "impostor_pairs_same": int(d_s.sum()),
                        "fnmr": float(miss.mean()),
                        "fmr_random": float(n_r.sum() / max(d_r.sum(), 1)),
                        "fmr_same": float(n_s.sum() / max(d_s.sum(), 1)),
                        "fmr_same_gender": float(n_g.sum() / max(d_g.sum(), 1)),
                        "auc_same": auc, "eer_same": eer,
                    }
                    row["fnmr_lo"], row["fnmr_hi"] = ratio_ci(p, miss, ones, args.boot, rng)
                    row["fmr_same_lo"], row["fmr_same_hi"] = ratio_ci(p, n_s, d_s, args.boot, rng)
                    row["fmr_same_gender_lo"], row["fmr_same_gender_hi"] = ratio_ci(p, n_g, d_g, args.boot, rng)
                    rows.append(row)
                    print(f"  {stratum:<7} {group:<9} FMR {f:.0e} | ids {row['ids']:>5} | "
                          f"FNMR {row['fnmr']:.4f} [{row['fnmr_lo']:.4f}, {row['fnmr_hi']:.4f}] | "
                          f"FMR rand {row['fmr_random']:.2e} | "
                          f"FMR same {row['fmr_same']:.2e} [{row['fmr_same_lo']:.2e}, {row['fmr_same_hi']:.2e}] | "
                          f"same+gen {row['fmr_same_gender']:.2e} | "
                          f"AUC same {auc:.4f} EER same {eer:.4f}", flush=True)

    out = pd.DataFrame(rows)
    base = out[out["group"] == "BRANCA"][["model", "stratum", "fmr_target", "fmr_same", "fnmr"]]
    base = base.rename(columns={"fmr_same": "fmr_same_branca", "fnmr": "fnmr_branca"})
    out = out.merge(base, on=["model", "stratum", "fmr_target"], how="left")
    out["fmr_same_ratio_vs_branca"] = out["fmr_same"] / out["fmr_same_branca"]
    out["fnmr_ratio_vs_branca"] = out["fnmr"] / out["fnmr_branca"]
    path = os.path.join(args.out_dir, "same_group_impostors.csv")
    tmp = path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)

    print("\nratios vs BRANCA at the global threshold (FMR same-group / FNMR)")
    view = out[out["group"] != "BRANCA"]
    for _, r in view.iterrows():
        print(f"  {r['model']:<8} {r['stratum']:<7} {r['group']:<9} FMR {r['fmr_target']:.0e} | "
              f"FMR same x{r['fmr_same_ratio_vs_branca']:.2f} | FNMR x{r['fnmr_ratio_vs_branca']:.2f}")
    print(f"\n{path}")


if __name__ == "__main__":
    main()