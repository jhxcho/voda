<h1 align="center">The Mask Is Not the Object:<br>Volumetric Supervision for 3D Gaussian Segmentation</h1>

<h3 align="center">
  <b>NeurIPS 2026</b>
</h3>

<p align="center">
  <a href="https://jhxcho.github.io/">Jeonghwan Cho</a> &nbsp;·&nbsp;
  <a href="https://minsu1206.github.io/">Minsu Kim</a> &nbsp;·&nbsp;
  <a href="https://shamanneo.github.io/">Junyoung Hong</a> &nbsp;·&nbsp;
  <a href="https://www.ciplab.kr/members/professor">Seon Joo Kim</a>
</p>

<p align="center">
  Yonsei University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.21383"><img src="https://img.shields.io/badge/arXiv-2611.21383-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  &nbsp;
  <a href="https://jhxcho.github.io/voda/"><img src="https://img.shields.io/badge/Project%20Page-4C88D0?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
</p>

---

## TODO

- [x] Paper on arXiv
- [x] Project page
- [x] Depth-aware rasterizer (CUDA)
- [x] VODA on LaGa, with training and evaluation on LERF-OVS and ScanNet
- [ ] Removal-3D benchmark (data and evaluation scenes)
- [ ] RDE (Removal Depth Error) evaluation

---

<p align="center">
  <b>VODA</b> supervises the Gaussians a pixel is made of, not just the ones it happens to show.
</p>

3D Gaussian segmentation methods learn per-Gaussian features through rendered
feature maps, so nearly all of the gradient goes to the few dominant
contributors at each pixel. Occluded and low-contribution Gaussians stay weakly
supervised: the rendered mask looks right while the 3D selection underneath is
incomplete, which shows the moment the object is removed.

<p align="center">
  <img src="assets/voda_motivation.png" width="100%">
</p>

VODA is a **plug-and-play supervision objective**. It adds two losses to a
method's feature learning and leaves the reconstructed scene, the feature
representation and the inference-time selection unchanged.

<p align="center">
  <img src="assets/voda_method.png" width="100%">
</p>

- **Depth-aware rasterizer.** The contributors along each ray are split at large
  depth gaps, and the cluster with the largest total contribution is selected.
- **Direct Gaussian-level supervision.** Every Gaussian in a selected cluster is
  pulled towards a detached, alpha-weighted target aggregated from the rendered
  feature map, bypassing contribution-weighted gradients.
- **Pixel-level push.** Rendered features of pixels in different masks are
  pushed apart.

## Code

| | |
|---|---|
| `rasterization/` | the depth-aware rasterizer and target gathering, a CUDA extension independent of any baseline |
| `baselines/laga/` | VODA on [LaGa](https://github.com/SJTU-DeepVisionLab/LaGa), with LERF-OVS and ScanNet evaluation |

`baselines/laga/` is the LaGa repository with files added and three small changes
to its code; [`baselines/laga/VODA.md`](baselines/laga/VODA.md) lists them.

## Installation

Set up LaGa's environment (Python 3.7, PyTorch 1.12.1, CUDA 11.6), which also
builds LaGa's own rasterizers:

```bash
cd baselines/laga
conda env create --file environment.yml
conda activate laga
```

Then build the VODA rasterizer and check it:

```bash
cd ../../rasterization
pip install .
python test.py
```

The rasterizer takes features of any dimension, so one build serves every
baseline.

Two checkpoints are needed, as for LaGa:

- Open-CLIP ViT-B/16 (`open_clip_pytorch_model.bin`): place it at
  `baselines/laga/clip_ckpt/` or point `VODA_CLIP_PATH` to it.
- SAM ViT-H ([`sam_vit_h_4b8939.pth`](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)),
  for mask extraction: point `VODA_SAM_CKPT` to it.

## Data

Download [LERF-OVS](https://drive.google.com/file/d/1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt/view?usp=sharing)
and [ScanNet](https://onedrive.live.com/?authkey=%21AIgsXZy3gl%5FuKmM&id=744D3E86422BE3C9%2139813&cid=744D3E86422BE3C9)
as linked by LaGa. ScanNet evaluation also needs the official
`<scene>_vh_clean_2.labels.ply` files.

```
lerf_ovs/
├── figurines | teatime | ramen | waldo_kitchen
└── label/<scene>/<frame>/<frame>_<query>.png
scannet/
├── scannet_2d/<scene>/                 color/, transforms_train.json, points3d.ply
└── scans/<scene>/<scene>_vh_clean_2.labels.ply
```

ScanNet is detected by `scannet` in the scene path, which switches LaGa to a
single mask level, the large (instance-level) SAM masks, so keep that word in
the path.

## Usage

One script per benchmark runs the whole pipeline for LaGa or LaGa + VODA:

```bash
cd baselines/laga
scripts/run_lerf.sh    laga <lerf_ovs> <output>     # LaGa,        paper Table 1
scripts/run_lerf.sh    voda <lerf_ovs> <output>     # LaGa + VODA, paper Table 1
scripts/run_scannet.sh laga <scannet>  <output>     # LaGa,        paper Table 2
scripts/run_scannet.sh voda <scannet>  <output>     # LaGa + VODA, paper Table 2
```

Append scene names to run a subset. For every scene the scripts

1. reconstruct the scene with 3DGS (`train_scene.py`; on ScanNet from the
   labelled point cloud, with densification off),
2. extract SAM masks and their CLIP features into the dataset
   (`preprocess.py`, written to `<scene>/language_features/`),
3. train the features (`train_affinity_features_voda.py`),
4. decompose the scene into objects (`full_mask_inference.py`),
5. evaluate (`eval_lerf.py` or `eval_scannet.py`).

Steps 1 and 2 are shared by both methods and skipped when their outputs
exist, so the second method reuses the first one's reconstruction and masks:

```
<output>/
├── scenes/<scene>/     3DGS reconstruction
├── laga/<scene>/       LaGa features, decomposition, results
└── voda/<scene>/       LaGa + VODA features, decomposition, results
```

The two methods differ only in step 3: `laga` runs
`train_affinity_features_voda.py --gather_weight 0 --push_weight 0`, which is
LaGa's `train_affinity_features.py` with the VODA losses switched off
(`diff` the two files). Extra training flags go in `TRAIN_ARGS`.

The steps can also be run one by one on a model directory:

```bash
python train_affinity_features_voda.py -m <model> --iteration 30000   # add --downsample on ScanNet
python full_mask_inference.py -m <model>
python eval_lerf.py -m <model> --label_dir <lerf_ovs>/label/<scene>   # or:
python eval_scannet.py -m <model> --scannet_root <scannet>
```

To see a selection, render a text query: the 2D mask, the selected Gaussians
alone (segmentation) and the scene without them (removal).

```bash
python render_query.py -m <model> --query "red apple" --stride 10     # every 10th camera
python eval_lerf.py -m <model> --label_dir <lerf_ovs>/label/<scene> --render   # the evaluated views
```

`EVAL_ARGS=--render scripts/run_lerf.sh ...` does the latter for every scene.
[`baselines/laga/VODA.md`](baselines/laga/VODA.md) lists the outputs.

### Inspecting the rasterizer

[`baselines/laga/pixel_gaussians.ipynb`](baselines/laga/pixel_gaussians.ipynb)
takes a reconstructed scene, a training view and a pixel, and compares the
Gaussians that pixel supervises under the standard 3DGS rasterizer (blending
weight `T·α > 0`) and under the depth-aware gather. It shows the two sets along
the ray, in 3D, and rendered alone from a second view. Both sets come from the
CUDA rasterizers themselves. It additionally needs `pip install plotly notebook`.

## Hyperparameters

The paper's values for LaGa are the defaults. All but `T_int` are shared
across the four baselines:

| flag | default | paper |
|---|---|---|
| `--gather_weight` | 0.5 | λ_direct |
| `--gather_interval` | 5 | T_int |
| `--push_weight` | 0.1 | λ_push |
| `--push_margin` | 0.3 | m |
| `--push_pairs` | 512 | \|Q\| |

The depth-clustering constants (γ = 15, τ_min = 0.05, τ_max = 1.0) are compiled
into the rasterizer, in [`rasterization/csrc/config.h`](rasterization/csrc/config.h).

## Applying VODA to another baseline

Only the baseline's feature-training loop changes. The rasterizer needs no
per-baseline setting: it reads the feature dimension from the feature map at
run time, and its depth-clustering constants in `config.h` are shared by all
baselines. Reconstruction, the feature representation and inference stay as
they are.

1. Install the rasterizer (`pip install rasterization`).
2. After rendering the feature map, gather a target for every Gaussian in a
   selected depth cluster, using the geometry of the Gaussians whose features
   are trained:

   ```python
   from voda_rasterization import gather_targets

   targets, selected = gather_targets(
       feature_map.detach(),                      # (C, H, W), as rendered for this camera
       xyz, opacity, scaling, rotation,           # (P, ...), activated and detached
       cam.world_view_transform, cam.full_proj_transform, cam.FoVx, cam.FoVy)
   ```

   `targets` is (P, C) and `selected` marks the Gaussians that received one.
   The feature map can be at any resolution; the Gaussians are projected at the
   feature map's size.
3. Add the two losses to the baseline's loss:
   - `L_direct` (Eq. 6): the distance between each selected Gaussian's feature
     and its target. The distance follows the baseline's feature space.
   - `L_push` (Eq. 7): `relu(cos − m)` over random pairs of foreground pixels
     that belong to different SAM masks, on the rendered feature map. The same
     for every baseline.

   ```python
   loss = baseline_loss + λ_direct * L_direct + λ_push * L_push
   ```

The `L_direct` distance follows the space of the baseline's own feature loss,
so that the direct loss compares features the way the baseline does;
λ_direct, λ_push and m are shared.

| baseline | `L_direct` distance |
|---|---|
| LaGa | cosine distance (cosine-based contrastive loss) |
| OpenGaussian | squared ℓ2, with features and targets mapped to [0, 1] |
| Gaussian Grouping | squared ℓ2 |
| ILGS | squared ℓ2 |

`direct_loss` and `push_loss` in
[`train_affinity_features_voda.py`](baselines/laga/train_affinity_features_voda.py)
are the reference implementation (about 40 lines), and
`diff train_affinity_features.py train_affinity_features_voda.py` shows the
whole change to LaGa.

## Citation

```bibtex
@misc{cho2026mask,
  title={The Mask Is Not the Object: Volumetric Supervision for 3D Gaussian Segmentation},
  author={Jeonghwan Cho and Minsu Kim and Junyoung Hong and Seon Joo Kim},
  year={2026},
  eprint={2611.21383},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.21383}
}
```

## Acknowledgments

VODA builds on [LaGa](https://github.com/SJTU-DeepVisionLab/LaGa) and
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting).
We thank their authors, and the authors of
[OpenGaussian](https://github.com/yanmin-wu/OpenGaussian),
[Gaussian Grouping](https://github.com/lkeab/gaussian-grouping) and
[ILGS](https://github.com/DCVL-3D/ILGS_release).

## License

`rasterization/` derives from the 3D Gaussian Splatting rasterizer and is under
its Inria/MPII license (non-commercial research and evaluation use).
`baselines/laga/` is under LaGa's terms.
