import argparse
import codecs
import csv
import os
import string
import sys

csv.field_size_limit(sys.maxsize)

REGIONS = {
    "NORTE": ["AC", "AM", "AP", "PA", "RO", "RR", "TO"],
    "NORDESTE": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "SUDESTE": ["ES", "MG", "RJ", "SP"],
    "SUL": ["PR", "RS", "SC"],
    "CENTRO_OESTE": ["DF", "GO", "MS", "MT"],
}


def region_of(uf, centro_oeste_label):
    for region, ufs in REGIONS.items():
        if uf in ufs:
            return centro_oeste_label if region == "CENTRO_OESTE" else region
    return ""


def detect_encoding(path):
    decoder = codecs.getincrementaldecoder("utf-8")()
    with open(path, "rb") as f:
        try:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                decoder.decode(chunk)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            return "latin-1"
    return "utf-8"


def template_fields(template):
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--new", default="politicos_PID_2020_new.csv")
    p.add_argument("--catalog", default="/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/csv/politicos_PID_final.csv")
    p.add_argument("--out-merged", default="politicos_PID_final_with2020.csv")
    p.add_argument("--tse-2020", nargs="+", required=True)
    p.add_argument("--perfil-template", required=True)
    p.add_argument("--foto-template", required=True)
    p.add_argument("--sep", default=";")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--centro-oeste", default="CENTROOESTE")
    args = p.parse_args()

    if os.path.abspath(args.out_merged) == os.path.abspath(args.catalog):
        raise SystemExit("--out-merged must differ from --catalog (the original catalog is never overwritten)")

    with open(args.new, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=args.sep)
        header = reader.fieldnames or []
        rows = list(reader)
    for col in ("PID", "SQ_CANDIDATO", "URL_PERFIL", "URL_FOTO"):
        if col not in header:
            raise SystemExit(f"column {col} missing in {args.new}. Columns: {header}")
    wanted = {r["SQ_CANDIDATO"] for r in rows}
    print(f"New rows: {len(rows)}")

    tse = {}
    tse_header = []
    for path in args.tse_2020:
        enc = detect_encoding(path)
        with open(path, encoding=enc, newline="", errors="replace") as f:
            reader = csv.DictReader(f, delimiter=";")
            tse_header = tse_header or (reader.fieldnames or [])
            for row in reader:
                sq = (row.get("SQ_CANDIDATO") or "").strip()
                if sq in wanted and sq not in tse:
                    tse[sq] = {k: (v or "").strip() for k, v in row.items() if k is not None}
        print(f"  {os.path.basename(path)} [{enc}]")

    available = set(tse_header) | set(header) | {"REGIAO"}
    for name, tpl in (("perfil", args.perfil_template), ("foto", args.foto_template)):
        unknown = template_fields(tpl) - available
        if unknown:
            raise SystemExit(f"--{name}-template uses unknown fields {sorted(unknown)}. Available: {sorted(available)}")

    filled, kept, no_tse = 0, 0, 0
    for row in rows:
        src = tse.get(row["SQ_CANDIDATO"])
        if src is None:
            no_tse += 1
            continue
        ctx = {**src, **{k: v for k, v in row.items() if v}}
        ctx["REGIAO"] = region_of(ctx.get("SG_UF", ""), args.centro_oeste)
        for col, tpl in (("URL_PERFIL", args.perfil_template), ("URL_FOTO", args.foto_template)):
            if row.get(col) and not args.overwrite:
                kept += 1
                continue
            row[col] = tpl.format_map(ctx)
            filled += 1

    write_csv_atomic(args.new, header, rows, args.sep)
    write_merged_atomic(args.catalog, args.out_merged, header, rows, args.sep)
    print(f"URL cells filled: {filled}, kept (already set): {kept}, rows without TSE match: {no_tse}")
    shown = set()
    for row in rows:
        region = region_of(row.get("SG_UF", ""), args.centro_oeste)
        if region in shown or not row.get("URL_PERFIL"):
            continue
        shown.add(region)
        print(f"Example {region or '?'} (PID {row['PID']}, {row.get('NM_URNA_CANDIDATO', '')}):\n"
              f"  URL_PERFIL = {row['URL_PERFIL']}\n  URL_FOTO   = {row['URL_FOTO']}")
    print(f"Written: {args.new}, {args.out_merged} (original catalog untouched)")


if __name__ == "__main__":
    main()