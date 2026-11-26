"""LaGa scene decomposition.

Clusters the per-view mask prototypes of the trained feature field into 3D
objects and attaches CLIP descriptors to each, writing
point_cloud/iteration_<N>/multi_lvl_*.pth for eval_lerf.py / eval_scannet.py.
Identical for LaGa and LaGa + VODA checkpoints.
"""
import os
import warnings
from argparse import ArgumentParser

import hdbscan
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render_contrastive_feature
from scene import Scene, GaussianModel, FeatureGaussianModel
from voda_utils import DESCRIPTORS_PER_OBJECT, FEATURE_DIM, MASK_SIZE_THRESH, feature_split, level_masks, mask_channels, mask_id_range


def dynamic_k_selection(feats, max_clusters, n_init=10):
    """K-Means with K chosen by silhouette score; returns the cluster centers."""
    feats_np = feats.cpu().numpy()
    best_score, best_centers = -1, feats.mean(dim=0, keepdim=True)
    for k in range(2, min(max_clusters, feats.shape[0]) + 1):
        model = KMeans(n_clusters=k, n_init=n_init, random_state=42)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always", ConvergenceWarning)
            labels = model.fit_predict(feats_np)
            if len(set(labels)) < k:
                continue
            try:
                score = silhouette_score(feats_np, labels)
            except Exception:
                continue
        if score > best_score:
            best_score, best_centers = score, torch.tensor(model.cluster_centers_).cuda()
    return best_centers


def multi_level_features(features, split):
    """Per-level normalized features, coarsest level first (LaGa's layout)."""
    normed, start = [], 0
    for dim in split:
        normed.append(F.normalize(features[..., start:start + dim], dim=-1))
        start += dim
    normed = torch.cat(normed, dim=-1)
    levels, end = [], 0
    for dim in split:
        end += dim
        levels.insert(0, F.normalize(normed[..., :end], dim=-1))
    return levels


@torch.no_grad()
def main():
    parser = ArgumentParser(description="LaGa scene decomposition")
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--feature_iteration", default=30000, type=int)
    args = get_combined_args(parser, target_cfg_file='cfg_args')

    dataset = model_params.extract(args)
    dataset.need_features = True
    dataset.need_masks = True
    pipe = pipeline_params.extract(args)

    channels = mask_channels(dataset.source_path)
    num_lvl = len(channels)
    split = feature_split(num_lvl)
    print(f"Mask channels {channels}, feature split {split}")

    scene_gaussians = GaussianModel(dataset.sh_degree)
    feature_gaussians = FeatureGaussianModel(FEATURE_DIM)
    scene = Scene(dataset, scene_gaussians, feature_gaussians, load_iteration=-1,
                  feature_load_iteration=args.feature_iteration, shuffle=False,
                  mode='eval', target='contrastive_feature')
    cameras = scene.getTrainCameras()
    background = torch.zeros(FEATURE_DIM, device="cuda")

    # 1. One prototype per (view, mask): the mask-averaged rendered feature.
    prototypes = [[] for _ in range(num_lvl)]
    kept_masks = [[] for _ in range(num_lvl)]
    for view in tqdm(cameras, desc="Mask prototypes"):
        view.feature_height, view.feature_width = view.image_height, view.image_width
        rendered = render_contrastive_feature(
            view, feature_gaussians, pipe, background, norm_point_features=True,
            multi_lvl_norm=True, multi_lvl_dim=split, smooth_type=None)['render'].permute(1, 2, 0)

        masks = level_masks(view.original_masks.cuda(), channels)
        features = multi_level_features(rendered, split)
        for lvl in range(num_lvl):
            keep = masks[lvl].sum(dim=(0, 1)) > MASK_SIZE_THRESH
            m = masks[lvl][:, :, keep]
            f = features[lvl]
            if f.shape[:2] != m.shape[:2]:
                f = F.interpolate(f.permute(2, 0, 1)[None], m.shape[:2], mode='bilinear',
                                  align_corners=False)[0].permute(1, 2, 0)
            prototypes[lvl].append(F.normalize(torch.einsum('hwc,hwf->fc', f, m), dim=-1))
            kept_masks[lvl].append(keep)
    prototypes = [torch.cat(p, 0) for p in prototypes]
    kept_masks = [torch.cat(k, 0) for k in kept_masks]

    # 2. Group prototypes into 3D objects.
    cluster_labels, cluster_centers = [], []
    for lvl in range(num_lvl):
        labels = hdbscan.HDBSCAN(min_cluster_size=5, cluster_selection_epsilon=0.1 * (lvl + 1)) \
            .fit_predict(prototypes[lvl].cpu().numpy())
        ids = np.unique(labels[labels != -1])
        centers = torch.stack([F.normalize(prototypes[lvl][labels == i].mean(0), dim=-1) for i in ids]) \
            if len(ids) else torch.zeros(0, prototypes[lvl].shape[-1], device="cuda")
        print(f"Level {lvl}: {len(ids)} objects")
        cluster_labels.append(labels)
        cluster_centers.append(centers)

    # 3. Gaussian-to-object affinities.
    point_features = multi_level_features(feature_gaussians.get_point_features, split)
    seg_scores = [torch.einsum('nc,bc->bn', cluster_centers[lvl], point_features[lvl])
                  for lvl in range(num_lvl)]

    # 4. CLIP embedding of every kept mask, aligned with the prototypes.
    mask_clip = []
    for ch in channels:
        feats = []
        for view in cameras:
            first, last = mask_id_range(view.original_masks, ch)
            feats.append(view.original_features.view(-1, 512)[first:last + 1])
        mask_clip.append(torch.cat(feats, 0))

    # 5. Up to DESCRIPTORS_PER_OBJECT CLIP descriptors per object, weighted by
    #    their agreement with the object's mean embedding.
    descriptors, weights = [], []
    for lvl in range(num_lvl):
        clip_feats = mask_clip[lvl][kept_masks[lvl]]
        lvl_desc, lvl_w = [], []
        for obj in tqdm(np.unique(cluster_labels[lvl]), desc=f"Descriptors level {lvl}"):
            if obj == -1:
                continue
            feats = F.normalize(clip_feats[torch.from_numpy(cluster_labels[lvl] == obj)].cuda().float(), dim=-1)
            mean = F.normalize(feats.mean(0), dim=-1)
            centers = dynamic_k_selection(feats, max_clusters=min(feats.shape[0], DESCRIPTORS_PER_OBJECT)).float()

            desc = torch.rand(DESCRIPTORS_PER_OBJECT, feats.shape[-1], device="cuda")
            desc[:len(centers)] = centers
            w = torch.zeros(DESCRIPTORS_PER_OBJECT, device="cuda")
            w[:len(centers)] = centers @ mean
            lvl_desc.append(desc)
            lvl_w.append(w)
        descriptors.append(torch.cat(lvl_desc, 0))
        weights.append(torch.cat(lvl_w, 0))

    out_dir = os.path.join(args.model_path, 'point_cloud', f'iteration_{args.feature_iteration}')
    torch.save(descriptors, os.path.join(out_dir, 'multi_lvl_cluster_features.pth'))
    torch.save(weights, os.path.join(out_dir, 'multi_lvl_cluster_feature_weights.pth'))
    torch.save(seg_scores, os.path.join(out_dir, 'multi_lvl_seg_scores.pth'))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
