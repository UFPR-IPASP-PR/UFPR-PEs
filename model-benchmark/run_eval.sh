#!/usr/bin/env bash
set -euo pipefail

STAGE=${1:?"uso: bash run_eval.sh freeze|prep|gate|embed|evaluate"}
TAG=${TAG:?"defina TAG (ex.: v2)"}
V3=/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3
MANIFEST=${MANIFEST:-}
FRAMES_ROOT=${FRAMES_ROOT:-}
ANNOT_ROOT=${ANNOT_ROOT:-}
CROPS_ROOT=${CROPS_ROOT:-$V3/${TAG}_eval_crops}
GALLERY_RAW=${GALLERY_RAW:-$V3/image_gallery}
GALLERY_ALIGNED=${GALLERY_ALIGNED:-$V3/image_gallery_aligned112}
GALLERY_EMB=${GALLERY_EMB:-output_v1val}
WEIGHTS_ADAFACE=${WEIGHTS_ADAFACE:-}
DEMO=${DEMO:-/nobackup3/face_rec_pep/UFPR_PEs/politicos_PID_completo.csv}
MODELS=${MODELS:-"adaface lvface kprpe"}
DATA=data
OUT=output_$TAG
LIST=$DATA/queries_${TAG}_crops_rel.txt
KPS_Q=$DATA/kps_queries_${TAG}.csv
KPS_G=$DATA/kps_gallery_aligned112.csv

py() {
  local env=$1
  shift
  conda run --no-capture-output -n "$env" python "$@"
}

# Consultam o registry dinamico de modelos (base.py) em vez de um case/if
# fixo por modelo: adicionar um modelo so exige editar o .py dele (ver
# conda_env / requires_weights / needs_keypoints em base.py::FaceEncoder).
py_meta() {
  py ufpr_pes base.py meta "$1" "$2"
}

env_of() {
  py_meta "$1" conda_env
}

weights_args() {
  if [ "$(py_meta "$1" requires_weights)" = "True" ]; then
    local var="WEIGHTS_$(echo "$1" | tr '[:lower:]' '[:upper:]')"
    echo "--weights ${!var:?defina $var para o modelo $1}"
  fi
}

kps_args() {
  if [ "$(py_meta "$1" needs_keypoints)" = "True" ]; then
    echo "--kps file --kps-file $KPS_Q"
  fi
}

need() {
  for var in "$@"; do
    if [ -z "${!var}" ]; then
      echo "defina $var" >&2
      exit 1
    fi
  done
}

stage_freeze() {
  mkdir -p "$OUT/env"
  git rev-parse HEAD > "$OUT/env/git_commit.txt" 2>/dev/null || echo "sem git" > "$OUT/env/git_commit.txt"
  git status --short > "$OUT/env/git_status.txt" 2>/dev/null || true
  for e in ufpr_pes fr-onnx fr-kprpe; do
    conda env export -n "$e" > "$OUT/env/$e.yml"
  done
  nvidia-smi --query-gpu=name,driver_version --format=csv > "$OUT/env/gpu.txt"
  echo ">>> ambiente registrado em $OUT/env"
}

stage_prep() {
  need MANIFEST FRAMES_ROOT ANNOT_ROOT
  py ufpr_pes ../analysis/v1_evaluate/build_query.py --tag "$TAG" --manifest "$MANIFEST" \
    --frames-root "$FRAMES_ROOT" --annot-root "$ANNOT_ROOT" --out-dir "$DATA"
  py ufpr_pes ../analysis/v1_evaluate/crop_queries.py --tag "$TAG" --frames-root "$FRAMES_ROOT" \
    --crops-root "$CROPS_ROOT" --out-dir "$DATA" --workers 8
  if [ ! -d "$GALLERY_ALIGNED" ]; then
    py ufpr_pes crop_gallery.py --gallery-dir "$GALLERY_RAW" --out-dir "$GALLERY_ALIGNED"
  fi
  py ufpr_pes kps_files.py --queries "$DATA/queries_${TAG}.parquet" \
    --out-queries "$KPS_Q" --out-gallery "$KPS_G"
  echo ">>> conferir: status todos ok, contagens de identidades e crops"
}

stage_gate() {
  for m in arcface $MODELS; do
    echo ">>> gate $m"
    py "$(env_of "$m")" embed.py check --model "$m" $(weights_args "$m") \
      --list "$LIST" --root "$CROPS_ROOT" --gallery-dir "$GALLERY_RAW" --limit 200 2>/dev/null \
      || echo ">>> GATE $m terminou com falha: revisar antes do embed"
  done
}

stage_embed() {
  mkdir -p "$OUT"
  for m in arcface $MODELS; do
    if [ "$(realpath "$GALLERY_EMB")" != "$(realpath "$OUT")" ]; then
      if [ ! -f "$GALLERY_EMB/${m}_gallery.npz" ]; then
        echo "galeria $GALLERY_EMB/${m}_gallery.npz nao encontrada" >&2
        exit 1
      fi
      ln -sfn "$(realpath "$GALLERY_EMB/${m}_gallery.npz")" "$OUT/${m}_gallery.npz"
    fi
    echo ">>> embed $m"
    py "$(env_of "$m")" embed.py frames --model "$m" $(weights_args "$m") $(kps_args "$m") \
      --out-dir "$OUT" --list "$LIST" --root "$CROPS_ROOT" 2>>"$OUT/embed_err.log"
    py "$(env_of "$m")" embed.py merge --model "$m" --tag frames --out-dir "$OUT"
  done
}

stage_evaluate() {
  py ufpr_pes evaluate.py strata --gallery "$OUT/arcface_gallery.npz" \
    --frames "$OUT/arcface_frames.npz" --easy 0.60 --hard 0.30 --out "$OUT/estratos_cs.npz"
  reports=()
  for m in $MODELS; do
    py ufpr_pes evaluate.py report --gallery "$OUT/${m}_gallery.npz" --frames "$OUT/${m}_frames.npz" \
      --strata "$OUT/estratos_cs.npz" --demographics "$DEMO" --out "$OUT/report_cs_${m}.json"
    reports+=("$OUT/report_cs_${m}.json")
  done
  # arcface definiu os estratos: entra so no RESULTADOS.md (para comparar com o
  # paper), nunca no compare entre modelos
  py ufpr_pes evaluate.py report --gallery "$OUT/arcface_gallery.npz" --frames "$OUT/arcface_frames.npz" \
    --strata "$OUT/estratos_cs.npz" --demographics "$DEMO" --allow-instrument \
    --out "$OUT/report_cs_arcface.json"
  py ufpr_pes evaluate.py compare "${reports[@]}" | tee "$OUT/tabela_cs.md"
  py ufpr_pes make_results_md.py --run "$OUT" --models arcface $MODELS
  py ufpr_pes group_diff.py --out-dir "$OUT" --queries "$DATA/queries_${TAG}.parquet" \
    --strata "$OUT/estratos_cs.npz" --root "$CROPS_ROOT" --models $MODELS \
    | tee "$OUT/group_diff_analysis.log"
}

case "$STAGE" in
  freeze) stage_freeze ;;
  prep) stage_prep ;;
  gate) stage_gate ;;
  embed) stage_embed ;;
  evaluate) stage_evaluate ;;
  *) echo "etapa desconhecida: $STAGE" >&2; exit 1 ;;
esac