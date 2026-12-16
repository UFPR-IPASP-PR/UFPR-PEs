import argparse
import codecs
import csv
import os
import re
import sys
import unicodedata
from collections import Counter

INVALID = {"", "-1", "-2", "-3", "-4", "#NULO#", "#NULO", "#NE#", "#NE", "NULO"}
MIN_TITULO = 10 ** 8
STRONG_KEYS = ["cpf", "titulo", "name_dob"]
WEAK_KEYS = ["name_ue", "name_uf"]
REPORT_COLS = ["SQ_CANDIDATO", "NM_CANDIDATO", "NM_URNA_CANDIDATO", "DS_CARGO", "NM_UE", "SG_UF",
               "MATCH_TYPE", "MATCHED_REF", "RACE_2020", "RACE_EXISTING"]

csv.field_size_limit(sys.maxsize)


def normalize(text):
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def valid(value):
    value = (value or "").strip()
    return value not in INVALID and not set(value) <= {"0"}


def read_rows(path, encoding, sep):
    with open(path, encoding=encoding, newline="", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=sep)
        header = reader.fieldnames or []
        rows = [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]
    return header, rows


def detect_encoding(path, requested):
    if requested != "auto":
        return requested
    decoder = codecs.getincrementaldecoder("utf-8")()
    with open(path, "rb") as f:
        try:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                decoder.decode(chunk)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            return "latin-1"
    return "utf-8"


def read_header(path, encoding, sep):
    with open(path, encoding=encoding, newline="", errors="replace") as f:
        return csv.DictReader(f, delimiter=sep).fieldnames or []


def stream_rows(path, encoding, sep):
    with open(path, encoding=encoding, newline="", errors="replace") as f:
        for row in csv.DictReader(f, delimiter=sep):
            yield {k: (v or "").strip() for k, v in row.items() if k is not None}


def identity_keys(row):
    keys = {}
    raw_cpf = row.get("NR_CPF_CANDIDATO", "")
    cpf = re.sub(r"\D", "", raw_cpf).zfill(11)
    if valid(raw_cpf) and len(cpf) == 11 and int(cpf) >= MIN_TITULO:
        keys["cpf"] = cpf
    raw_titulo = row.get("NR_TITULO_ELEITORAL_CANDIDATO", "")
    titulo = re.sub(r"\D", "", raw_titulo).zfill(12)
    if valid(raw_titulo) and len(titulo) == 12 and valid(titulo) and int(titulo) >= MIN_TITULO:
        keys["titulo"] = titulo
    name = normalize(row.get("NM_CANDIDATO", ""))
    if name:
        dob = row.get("DT_NASCIMENTO", "")
        if valid(dob):
            keys["name_dob"] = f"{name}|{dob}"
        ue = row.get("SG_UE", "")
        if valid(ue):
            keys["name_ue"] = f"{name}|{ue}"
        uf = row.get("SG_UF", "")
        if valid(uf):
            keys["name_uf"] = f"{name}|{uf}"
    return keys


def is_elected(row):
    return normalize(row.get("DS_SIT_TOT_TURNO", "")).startswith("eleito")


def write_csv_atomic(path, header, rows, sep):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, delimiter=sep, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def write_merged_atomic(catalog_path, merged_path, header, new_rows, sep):
    with open(catalog_path, encoding="utf-8", newline="") as f:
        original = f.read()
    if original and not original.endswith("\n"):
        original += "\n"
    tmp = f"{merged_path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(original)
        w = csv.DictWriter(f, fieldnames=header, delimiter=sep, extrasaction="ignore", lineterminator="\n")
        w.writerows(new_rows)
    os.replace(tmp, merged_path)


def numeric_max(values):
    nums = [int(v) for v in values if v and v.isdigit()]
    return max(nums) if nums else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tse-2020", nargs="+", required=True)
    p.add_argument("--tse-existing", nargs="+", required=True)
    p.add_argument("--catalog", default="/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/csv/politicos_PID_final.csv")
    p.add_argument("--catalog-sep", default=";")
    p.add_argument("--map")
    p.add_argument("--map-sep", default=",")
    p.add_argument("--tse-encoding", default="auto")
    p.add_argument("--pid-start", type=int, default=0)
    p.add_argument("--out-new", default="politicos_PID_2020_new.csv")
    p.add_argument("--out-merged", default="politicos_PID_final_with2020.csv")
    p.add_argument("--out-report", default="match_2020_report.csv")
    args = p.parse_args()

    if os.path.abspath(args.out_merged) == os.path.abspath(args.catalog):
        raise SystemExit("--out-merged must differ from --catalog (the original catalog is never overwritten)")

    cat_header, catalog = read_rows(args.catalog, "utf-8", args.catalog_sep)
    if "PID" not in cat_header:
        raise SystemExit(f"catalog has no PID column. Columns: {cat_header}")
    print(f"Catalog: {len(catalog)} rows, {len(cat_header)} columns")

    map_rows = []
    if args.map:
        _, map_rows = read_rows(args.map, "utf-8", args.map_sep)

    existing_sq = {r["SQ_CANDIDATO"] for r in catalog if r.get("SQ_CANDIDATO")}
    existing_sq |= {r["SQ_CANDIDATO"] for r in map_rows if r.get("SQ_CANDIDATO")}
    if not existing_sq:
        raise SystemExit("no SQ_CANDIDATO in catalog or map: cannot link catalog to TSE files (pass --map)")
    print(f"Existing SQ_CANDIDATO known: {len(existing_sq)}")

    index = {k: {} for k in STRONG_KEYS + WEAK_KEYS}
    race_of = {}

    def add_identity(row, ref):
        for kind, value in identity_keys(row).items():
            index[kind].setdefault(value, ref)
        if row.get("DS_COR_RACA"):
            race_of.setdefault(ref, row["DS_COR_RACA"])

    for row in catalog:
        add_identity(row, f"PID:{row['PID']}")

    linked_sq = set()
    for path in args.tse_existing:
        n_rows, n = 0, 0
        enc = detect_encoding(path, args.tse_encoding)
        for row in stream_rows(path, enc, ";"):
            n_rows += 1
            sq = row.get("SQ_CANDIDATO", "")
            if sq in existing_sq:
                add_identity(row, f"SQ:{sq}")
                linked_sq.add(sq)
                n += 1
        print(f"  {os.path.basename(path)} [{enc}]: {n_rows} rows, {n} linked to the catalog")
    coverage = len(linked_sq) / len(existing_sq)
    print(f"Catalog SQs found in existing TSE files: {len(linked_sq)}/{len(existing_sq)} ({coverage:.1%})")
    if coverage < 0.9:
        print("WARNING: low coverage, dedup will rely on catalog columns only for the missing part")
    print("Identity keys available for existing people: " + ", ".join(f"{k}={len(v)}" for k, v in index.items()))

    tse_header, elected, n_rows = [], {}, 0
    for path in args.tse_2020:
        enc = detect_encoding(path, args.tse_encoding)
        print(f"  {os.path.basename(path)} [{enc}]")
        tse_header = tse_header or read_header(path, enc, ";")
        for row in stream_rows(path, enc, ";"):
            n_rows += 1
            if is_elected(row) and row.get("SQ_CANDIDATO"):
                elected.setdefault(row["SQ_CANDIDATO"], row)
    missing_cols = [c for c in ("SQ_CANDIDATO", "DS_SIT_TOT_TURNO", "NM_CANDIDATO") if c not in tse_header]
    if missing_cols:
        raise SystemExit(f"TSE 2020 file lacks required columns {missing_cols}. Columns: {tse_header}")
    print(f"TSE 2020: {len(args.tse_2020)} file(s), {n_rows} rows, {len(elected)} unique elected candidates")

    report, new_rows = [], []
    match_counts = Counter()
    race_changes = Counter()
    for sq, row in elected.items():
        keys = identity_keys(row)
        match_type, ref = "new", ""
        for kind in STRONG_KEYS + WEAK_KEYS:
            if kind in keys and keys[kind] in index[kind]:
                match_type, ref = kind, index[kind][keys[kind]]
                break
        match_counts[match_type] += 1
        race_existing = race_of.get(ref, "") if ref else ""
        if match_type in STRONG_KEYS and race_existing and row.get("DS_COR_RACA"):
            race_changes["changed" if normalize(race_existing) != normalize(row["DS_COR_RACA"]) else "same"] += 1
        report.append({
            "SQ_CANDIDATO": sq, "NM_CANDIDATO": row.get("NM_CANDIDATO", ""),
            "NM_URNA_CANDIDATO": row.get("NM_URNA_CANDIDATO", ""), "DS_CARGO": row.get("DS_CARGO", ""),
            "NM_UE": row.get("NM_UE", ""), "SG_UF": row.get("SG_UF", ""),
            "MATCH_TYPE": match_type, "MATCHED_REF": ref,
            "RACE_2020": row.get("DS_COR_RACA", ""), "RACE_EXISTING": race_existing,
        })
        if match_type == "new":
            new_rows.append(row)

    floor = max(numeric_max(r["PID"] for r in catalog),
                numeric_max(r.get("PID", "") for r in map_rows),
                numeric_max(r.get("ID_CSV", "") for r in map_rows)) + 1
    pid_start = args.pid_start or floor
    if pid_start < floor:
        raise SystemExit(f"--pid-start {pid_start} would collide with existing PID/ID_CSV values (min allowed {floor})")

    new_rows.sort(key=lambda r: (r.get("SG_UF", ""), r.get("NM_UE", ""), r.get("SQ_CANDIDATO", "")))
    out_rows = []
    for i, row in enumerate(new_rows):
        out = {col: row.get(col, "") for col in cat_header}
        out["PID"] = str(pid_start + i)
        out_rows.append(out)

    unfilled = [c for c in cat_header if c != "PID" and c not in tse_header]
    write_csv_atomic(args.out_new, cat_header, out_rows, args.catalog_sep)
    write_merged_atomic(args.catalog, args.out_merged, cat_header, out_rows, args.catalog_sep)
    write_csv_atomic(args.out_report, REPORT_COLS, report, ";")

    print("\nMatch result for 2020 elected:")
    for kind in STRONG_KEYS + WEAK_KEYS + ["new"]:
        print(f"  {kind:10s} {match_counts.get(kind, 0)}")
    print(f"Weak matches to review (name_ue/name_uf): {sum(match_counts.get(k, 0) for k in WEAK_KEYS)} -> {args.out_report}")
    if race_changes:
        total = sum(race_changes.values())
        print(f"Race/color declaration changed between elections (strong matches): "
              f"{race_changes['changed']}/{total} ({race_changes['changed'] / total:.1%})")
    if out_rows:
        print(f"New PIDs: {len(out_rows)} ({out_rows[0]['PID']} .. {out_rows[-1]['PID']})")
        for cargo, n in Counter(r.get("DS_CARGO", "") for r in out_rows).most_common():
            print(f"  {cargo:22s} {n}")
    if unfilled:
        print(f"WARNING: catalog columns not present in the TSE 2020 file, left empty: {unfilled}")
    print(f"\nWritten: {args.out_new}, {args.out_merged} (original catalog untouched), {args.out_report}")


if __name__ == "__main__":
    main()