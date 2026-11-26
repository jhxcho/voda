#!/usr/bin/env bash
# LERF-OVS (paper Table 1), end to end for LaGa or LaGa + VODA:
# 3DGS reconstruction, SAM masks and CLIP features, feature training,
# scene decomposition and evaluation. See pipeline.sh for the output layout.
#
# Usage: scripts/run_lerf.sh <laga|voda> <lerf_ovs> <output> [scene ...]
#
# Environment: VODA_SAM_CKPT (SAM ViT-H checkpoint, needed for mask extraction),
# VODA_CLIP_PATH (Open-CLIP ViT-B/16 checkpoint), TRAIN_ARGS (extra training flags),
# EVAL_ARGS=--render (also save segmentation and removal renders).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/pipeline.sh

USAGE="usage: $0 <laga|voda> <lerf_ovs> <output> [scene ...]"
METHOD=${1:?$USAGE}; DATA=${2:?$USAGE}; OUT=${3:?$USAGE}
shift 3
check_method "${METHOD}"
if [ $# -gt 0 ]; then SCENES=("$@"); else SCENES=(figurines teatime ramen waldo_kitchen); fi

for scene in "${SCENES[@]}"; do
    echo "=== ${METHOD} ${scene} ==="
    SRC="${DATA}/${scene}"
    MODEL="${OUT}/${METHOD}/${scene}"
    reconstruct "${SRC}" "${OUT}/scenes/${scene}"
    extract_masks "${SRC}"
    link_scene "${OUT}/scenes/${scene}" "${MODEL}"
    train_features "${SRC}" "${MODEL}"
    decompose "${SRC}" "${MODEL}"
    python eval_lerf.py -m "${MODEL}" -s "${SRC}" --label_dir "${DATA}/label/${scene}" ${EVAL_ARGS:-}
done
