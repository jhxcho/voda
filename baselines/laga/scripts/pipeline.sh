# Shared by run_lerf.sh and run_scannet.sh; not meant to be run directly.
#
# Layout under <output>:
#   scenes/<scene>/     3DGS reconstruction, shared by both methods
#   <method>/<scene>/   features, decomposition and results of laga or voda
# SAM masks and CLIP features are written into the dataset (<scene>/language_features).
# Steps whose outputs already exist are skipped.

ITER=30000

check_method() {
    case "$1" in
        laga) METHOD_ARGS="--gather_weight 0 --push_weight 0" ;;
        voda) METHOD_ARGS="" ;;
        *) echo "method must be 'laga' or 'voda', got '$1'" >&2; exit 1 ;;
    esac
}

# reconstruct <source> <scene_model> [train_scene.py args]
reconstruct() {
    local src=$1 model=$2; shift 2
    if [ -f "${model}/point_cloud/iteration_${ITER}/scene_point_cloud.ply" ]; then
        echo "[skip] reconstruction: ${model}"
        return
    fi
    python train_scene.py -s "${src}" -m "${model}" "$@"
}

# extract_masks <source> [preprocess.py args]
extract_masks() {
    local src=$1; shift
    if [ -d "${src}/language_features" ]; then
        echo "[skip] SAM masks and CLIP features: ${src}/language_features"
        return
    fi
    python preprocess.py --dataset_path "${src}" "$@"
}

# link_scene <scene_model> <feature_model>: a feature model reading the shared reconstruction
link_scene() {
    local scene=$1 model=$2
    mkdir -p "${model}/point_cloud/iteration_${ITER}"
    cp "${scene}/cfg_args" "${model}/"
    [ -f "${scene}/cameras.json" ] && cp "${scene}/cameras.json" "${model}/"
    ln -sfn "$(realpath "${scene}/point_cloud/iteration_${ITER}/scene_point_cloud.ply")" \
        "${model}/point_cloud/iteration_${ITER}/scene_point_cloud.ply"
}

# train_features <source> <feature_model> [train_affinity_features_voda.py args]
train_features() {
    local src=$1 model=$2; shift 2
    python train_affinity_features_voda.py -m "${model}" -s "${src}" --iteration ${ITER} ${METHOD_ARGS} ${TRAIN_ARGS:-} "$@"
}

# decompose <source> <feature_model>: objects and CLIP descriptors
decompose() {
    python full_mask_inference.py -m "$2" -s "$1"
}
