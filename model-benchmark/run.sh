#!/usr/bin/env bash
set -euo pipefail

LIST=${LIST:?defina LIST com o csv/jsonl/txt de frames}
ROOT=${ROOT:?defina ROOT com a raiz dos frames}
GALLERY=${GALLERY:-/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/image_gallery}
GALLERY_ALIGN=${GALLERY_ALIGN:-detect}
DEMO=${DEMO:-/nobackup3/face_rec_pep/UFPR_PEs/politicos_PID_completo.csv}
OUT=${OUT:-output_v1val}
MODELOS=${MODELOS:-"arcface adaface lvface kprpe"}
SKIP_STRATA=${SKIP_STRATA:-0}
SKIP_CHECK=${SKIP_CHECK:-0}

extrair() {
  local m=$1
  local w_var="WEIGHTS_${m^^}"
  local w=${!w_var:-}
  local args=(--model "$m" --out-dir "$OUT")
  [ -n "$w" ] && args+=(--weights "$w")

  if [ "$SKIP_CHECK" = "0" ]; then
    python embed.py check "${args[@]}" --list "$LIST" --root "$ROOT" --gallery-dir "$GALLERY" --limit 200
  fi
  python embed.py gallery "${args[@]}" --gallery-dir "$GALLERY" --align "$GALLERY_ALIGN"
  python embed.py frames "${args[@]}" --list "$LIST" --root "$ROOT"
  python embed.py merge --model "$m" --tag gallery --out-dir "$OUT"
  python embed.py merge --model "$m" --tag frames --out-dir "$OUT"
  python -c "import numpy as np; d = np.load('$OUT/${m}_gallery.npz', allow_pickle=True); print('>>> $m gallery:', {k: d[k].shape for k in d.files})"
}

ESTRATOS="$OUT/estratos_cs.npz"
if [ "$SKIP_STRATA" = "0" ]; then
  extrair arcface
  python evaluate.py strata \
    --gallery "$OUT/arcface_gallery.npz" \
    --frames "$OUT/arcface_frames.npz" \
    --easy 0.60 --hard 0.30 \
    --out "$ESTRATOS"
  echo
  echo ">>> total esperado de frames: 424934 (easy + medium + hard)"
  echo ">>> paper (pre-validacao): easy 240085 / medium 280008 / hard 27426"
  echo
fi

REPORTS=()
for m in $MODELOS; do
  if [ ! -f "$OUT/${m}_frames.npz" ]; then
    extrair "$m"
  fi
  python evaluate.py report \
    --gallery "$OUT/${m}_gallery.npz" --frames "$OUT/${m}_frames.npz" \
    --strata "$ESTRATOS" --demographics "$DEMO" \
    --out "$OUT/report_cs_${m}.json"
  REPORTS+=("$OUT/report_cs_${m}.json")
done

python evaluate.py compare "${REPORTS[@]}" | tee "$OUT/tabela_cs.md"
echo