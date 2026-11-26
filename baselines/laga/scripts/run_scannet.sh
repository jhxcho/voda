#!/usr/bin/env bash
# ScanNet (paper Table 2), end to end for LaGa or LaGa + VODA:
# 3DGS reconstruction, SAM masks and CLIP features, feature training,
# scene decomposition and evaluation. See pipeline.sh for the output layout.
#
# Scenes are reconstructed from the labelled point cloud with densification
# off, so Gaussians and labelled points correspond one to one for evaluation.
#
# Usage: scripts/run_scannet.sh <laga|voda> <scannet> <output> [scene ...]
#
# Environment: VODA_SAM_CKPT (SAM ViT-H checkpoint, needed for mask extraction),
# VODA_CLIP_PATH (Open-CLIP ViT-B/16 checkpoint), TRAIN_ARGS (extra training flags).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/pipeline.sh

USAGE="usage: $0 <laga|voda> <scannet> <output> [scene ...]"
METHOD=${1:?$USAGE}; DATA=${2:?$USAGE}; OUT=${3:?$USAGE}
shift 3
check_method "${METHOD}"
if [ $# -gt 0 ]; then SCENES=("$@"); else SCENES=(scene0000_00 scene0062_00 scene0070_00 scene0097_00 scene0140_00 scene0200_00 scene0347_00 scene0400_00 scene0590_00 scene0645_00); fi

for scene in "${SCENES[@]}"; do
    echo "=== ${METHOD} ${scene} ==="
    SRC="${DATA}/scannet_2d/${scene}"
    MODEL="${OUT}/${METHOD}/${scene}"
    reconstruct "${SRC}" "${OUT}/scenes/${scene}" --densify_until_iter -1
    extract_masks "${SRC}" --image_dir color
    link_scene "${OUT}/scenes/${scene}" "${MODEL}"
    train_features "${SRC}" "${MODEL}" --downsample
    decompose "${SRC}" "${MODEL}"
    python eval_scannet.py -m "${MODEL}" -s "${SRC}" --scannet_root "${DATA}"
done
