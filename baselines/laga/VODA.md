# VODA on LaGa

This directory is [LaGa](https://github.com/SJTU-DeepVisionLab/LaGa) with the
files below added and three changes to LaGa's own code:

- `scene/gaussian_model_ff.py` called the `get_point_features` property as a
  function when saving, which made feature training crash at its final save.
- `train_affinity_features.py` trains ScanNet on the large (instance-level) SAM
  channel 3 instead of channel 0.
- `preprocess.py` writes to `language_features/`, the folder the scene loaders
  read (it wrote `language_features_test/`), and takes the image folder
  (`--image_dir`, `color` on ScanNet) and the SAM and CLIP checkpoints as
  arguments instead of hard-coded paths.

| file | |
|---|---|
| `train_affinity_features_voda.py` | LaGa's `train_affinity_features.py` plus `L_direct` and `L_push` |
| `full_mask_inference.py` | scene decomposition into objects with CLIP descriptors |
| `eval_lerf.py` | LERF-OVS 3D object selection: mIoU, mAcc@0.25 |
| `eval_scannet.py` | ScanNet text-query semantic segmentation: mIoU, mAcc |
| `render_query.py` | renders any text query: mask, segmentation and removal |
| `query.py` | LaGa's text query and the renders, shared by the three scripts above |
| `pixel_gaussians.ipynb` | the Gaussians one pixel supervises, standard rasterizer vs. depth-aware |
| `voda_utils.py` | mask levels and constants shared by the scripts |
| `scripts/` | end-to-end runs for LERF-OVS and ScanNet, for LaGa or LaGa + VODA |

Only `train_affinity_features_voda.py` is VODA. Decomposition, evaluation and
rendering are identical for LaGa and LaGa + VODA checkpoints, and
`diff train_affinity_features.py train_affinity_features_voda.py` shows
everything VODA changes in training.

## Mask levels

LaGa learns a hierarchy over SAM mask levels. The levels follow from the scene
path:

| scene path contains | SAM channels | feature split |
|---|---|---|
| `scannet` | large (3) | [32] |
| `3dovs` | default (0) | [32] |
| anything else | small, medium, large (1, 2, 3) | [16, 8, 8] |

`L_push` samples pixel pairs from the coarsest of these channels.

## Rendering a query

A text query selects a set of Gaussians. Three renders show the selection:

- **mask**: the selected Gaussians splatted to a binary 2D mask, as evaluated
  on LERF-OVS;
- **segmentation**: only the selected Gaussians, on white;
- **removal**: the scene without the selected Gaussians.

`eval_lerf.py --render` saves these for every evaluated query and view.
`render_query.py` renders any query in any view:

```bash
python render_query.py -m <model> --query "red apple" "green apple"            # every camera
python render_query.py -m <model> --query "red apple" --views frame_00041 frame_00105
python render_query.py -m <model> --query "red apple" --stride 10               # every 10th camera
```

## Outputs

`scripts/run_*.sh` writes the reconstruction to `<output>/scenes/<scene>` and
each method's model to `<output>/{laga,voda}/<scene>`, which links the
reconstruction. Under `<model>/point_cloud/iteration_30000/`:

```
contrastive_feature_point_cloud.ply     features (training)
multi_lvl_*.pth                         objects and descriptors (full_mask_inference.py)
lerf_results.json                       per-mask IoU and the summary (eval_lerf.py)
lerf_masks/<frame>_<query>.png          rendered selections (eval_lerf.py)
lerf_renders/                           eval_lerf.py --render
    rgb/<frame>.png
    segmentation/<frame>_<query>.png
    removal/<frame>_<query>.png
scannet_results.json                    mIoU, mAcc per class split (eval_scannet.py)
query_renders/                          render_query.py
    rgb/<view>.png
    <query>/{mask,segmentation,removal}/<view>.png
    <query>/selection.npy               per-Gaussian selection in [0, 1]
```

`<model>/voda_args.json` records the VODA hyperparameters of the run.
