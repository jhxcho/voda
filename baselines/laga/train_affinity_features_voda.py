#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# Modified by Jiazhong Cen, 2025
#
# VODA: LaGa's train_affinity_features.py plus the direct Gaussian-level loss
# and the pixel-level push loss (paper Sec. 3.3-3.4).

import json
import os
from argparse import ArgumentParser
from random import randint

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args
from gaussian_renderer import network_gui, render_contrastive_feature
from scene import Scene, GaussianModel, FeatureGaussianModel
from utils.general_utils import safe_state
from voda_utils import MASK_SIZE_THRESH, feature_split, level_masks, mask_channels

try:
    from voda_rasterization import gather_targets
except ImportError as e:
    raise ImportError(f"{e}\nBuild the VODA rasterizer first: pip install ../../rasterization") from e


def direct_loss(feature_gaussians, viewpoint_cam, feature_map):
    """L_direct (paper Eq. 6, cosine distance for LaGa as in Eq. 10)."""
    features = feature_gaussians.get_point_features
    targets, selected = gather_targets(
        feature_map.detach(),
        feature_gaussians.get_xyz.detach(),
        feature_gaussians.get_opacity.detach(),
        feature_gaussians.get_scaling.detach(),
        feature_gaussians.get_rotation.detach(),
        viewpoint_cam.world_view_transform,
        viewpoint_cam.full_proj_transform,
        viewpoint_cam.FoVx, viewpoint_cam.FoVy)
    if not selected.any():
        return features.sum() * 0
    cos = F.cosine_similarity(features[selected], targets[selected], dim=-1, eps=1e-6)
    return (1 - cos).mean()


def push_loss(feature_map, mask_ids, num_pairs, margin):
    """L_push (paper Eq. 7) over random foreground pixel pairs from different masks."""
    C = feature_map.shape[0]
    features = feature_map.reshape(C, -1).T
    mask_ids = mask_ids.reshape(-1)

    fg = torch.nonzero(mask_ids > 0).squeeze(1)
    if fg.numel() < 2:
        return feature_map.sum() * 0
    a = fg[torch.randint(0, fg.numel(), (num_pairs,), device=fg.device)]
    b = fg[torch.randint(0, fg.numel(), (num_pairs,), device=fg.device)]
    different = mask_ids[a] != mask_ids[b]
    if not different.any():
        return feature_map.sum() * 0

    cos = F.cosine_similarity(features[a[different]], features[b[different]], dim=-1, eps=1e-6)
    return F.relu(cos - margin).mean()


def training(dataset, opt, pipe, iteration, args):

    dataset.need_features = False
    dataset.need_masks = True

    gaussians = GaussianModel(dataset.sh_degree)
    feature_gaussians = FeatureGaussianModel(dataset.feature_dim)

    sample_rate = 0.2 if 'Replica' in dataset.source_path else 1.0
    scene = Scene(dataset, gaussians, feature_gaussians, load_iteration=iteration, shuffle=False, target='contrastive_feature', mode='train', sample_rate=sample_rate)

    print('Number of 3D Gaussians:', gaussians.get_xyz.shape[0])

    channels = mask_channels(dataset.source_path)
    num_lvl = len(channels)
    ADJUSTABLE = 'scannet' in dataset.source_path
    print('Gaussian adjustable:', ADJUSTABLE)
    feature_gaussians.change_to_segmentation_mode(opt, "contrastive_feature", fixed_feature=False, adjustable=ADJUSTABLE, opacity_adjustable=True)

    MULTI_LVL_DIM = feature_split(num_lvl)

    del gaussians
    torch.cuda.empty_cache()

    with open(os.path.join(dataset.model_path, "voda_args.json"), "w") as f:
        json.dump({k: getattr(args, k) for k in ("gather_weight", "gather_interval", "push_weight", "push_margin", "push_pairs")}, f, indent=2)

    background = torch.ones([dataset.feature_dim], dtype=torch.float32, device="cuda") if dataset.white_background else torch.zeros([dataset.feature_dim], dtype=torch.float32, device="cuda")

    viewpoint_stack = None
    progress_bar = tqdm(range(0, opt.iterations), desc="Training progress")

    for iteration in range(1, opt.iterations + 1):

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        with torch.no_grad():
            sam_masks = viewpoint_cam.original_masks.cuda().float()
            multi_lvl_masks_before_filt = level_masks(sam_masks, channels)
            multi_lvl_masks = []
            for lvl in range(num_lvl):
                tmp_mask = multi_lvl_masks_before_filt[lvl]
                mask_non_zero_count = tmp_mask.sum(dim = (0,1))
                fi = mask_non_zero_count > MASK_SIZE_THRESH

                for sub_lvl in range(0, lvl):
                    tmp_mask2 = multi_lvl_masks_before_filt[sub_lvl]

                    intersection = torch.einsum('hwc,hwf->cf', tmp_mask, tmp_mask2)
                    union = tmp_mask.sum(dim = 0).sum(dim = 0).unsqueeze(-1) + tmp_mask2.sum(dim = 0).sum(dim = 0) - intersection
                    inter_over_union = intersection / union
                    t_fi = torch.logical_and(fi, inter_over_union.max(dim = 1)[0] < 0.8)
                    fi = fi if t_fi.count_nonzero() == 0 else t_fi

                multi_lvl_masks.append(tmp_mask[:,:,fi])

            viewpoint_cam.feature_height, viewpoint_cam.feature_width = viewpoint_cam.image_height, viewpoint_cam.image_width

        render_pkg_feat = render_contrastive_feature(viewpoint_cam, feature_gaussians, pipe, background, norm_point_features=True, multi_lvl_norm=True, multi_lvl_dim=MULTI_LVL_DIM, smooth_type = None, smooth_weights=None)
        feature_map = render_pkg_feat["render"]

        rendered_features = torch.nn.functional.interpolate(feature_map.unsqueeze(0), viewpoint_cam.original_masks.shape[-2:], mode='bilinear').squeeze(0)

        if args.downsample:
            rendered_features = torch.nn.functional.interpolate(rendered_features.unsqueeze(0),(rendered_features.shape[-2]//args.downsample_scale, rendered_features.shape[-1]//args.downsample_scale), mode='bilinear').squeeze(0)
            multi_lvl_masks = [torch.nn.functional.interpolate(mlm.unsqueeze(0).permute([0,3,1,2]), rendered_features.shape[-2:], mode='nearest').squeeze(0).permute([1,2,0]) for mlm in multi_lvl_masks]

        # LaGa's contrastive objective, unchanged.
        multi_lvl_rendered_feature_norm = 0
        pre_dim = 0
        for dim in MULTI_LVL_DIM:
            multi_lvl_rendered_feature_norm += rendered_features[pre_dim:pre_dim+dim, :,:].norm(dim = 0).mean()
            pre_dim += dim

        rendered_feature_norm = multi_lvl_rendered_feature_norm / len(MULTI_LVL_DIM)
        rendered_feature_norm_reg = (1-rendered_feature_norm)**2

        rendered_features = rendered_features.permute([1,2,0])
        multi_lvl_features = []
        pre_dim = 0
        for dim in MULTI_LVL_DIM:
            multi_lvl_features.insert(0, rendered_features[:,:,0:pre_dim+dim])
            pre_dim += dim

        multi_lvl_prototypes = [torch.nn.functional.normalize(torch.einsum('hwc,hwf->fc', mlf, mlm), dim = -1, p = 2) for mlf, mlm in zip(multi_lvl_features, multi_lvl_masks)]
        multi_lvl_cos_seg = [torch.einsum('fc,hwc->hwf', mlp, torch.nn.functional.normalize(mlf, dim = -1, p = 2)) for mlp, mlf in zip(multi_lvl_prototypes, multi_lvl_features)]

        fine_mask_on_coarse_prototypes = [torch.nn.functional.normalize(torch.einsum('hwc,hwf->fc', mlf, mlm), dim = -1, p = 2) for mlf, mlm in zip(multi_lvl_features[1:], multi_lvl_masks[:-1])]
        fine_mask_on_coarse_cos_seg = [torch.einsum('fc,hwc->hwf', mlp, torch.nn.functional.normalize(mlf, dim = -1, p = 2)) for mlp, mlf in zip(fine_mask_on_coarse_prototypes, multi_lvl_features[1:])]

        coarse_mask_on_fine_prototypes = [torch.nn.functional.normalize(torch.einsum('hwc,hwf->fc', mlf, mlm), dim = -1, p = 2) for mlf, mlm in zip(multi_lvl_features[:-1], multi_lvl_masks[1:])]
        coarse_mask_on_fine_cos_seg = [torch.einsum('fc,hwc->hwf', mlp, torch.nn.functional.normalize(mlf, dim = -1, p = 2)) for mlp, mlf in zip(coarse_mask_on_fine_prototypes, multi_lvl_features[:-1])]

        multi_lvl_loss = 0
        if num_lvl > 1:
            for lvl in range(num_lvl):
                pos_mask = multi_lvl_masks[lvl] == 1
                neg_mask = multi_lvl_masks[lvl] == 0

                neg_sample_rate = pos_mask.sum(dim = (0,1)) / neg_mask.sum(dim = (0,1))
                random_num = torch.rand_like(multi_lvl_cos_seg[lvl])
                sampled_neg_mask = torch.logical_and(neg_mask, random_num < neg_sample_rate)
                sampled_neg_mask = torch.logical_or(sampled_neg_mask, torch.logical_and(multi_lvl_cos_seg[lvl] > 0.5, neg_mask))

                if lvl == 0:
                    multi_lvl_loss += -torch.min(multi_lvl_cos_seg[lvl], fine_mask_on_coarse_cos_seg[lvl])[pos_mask].mean() + torch.relu((multi_lvl_cos_seg[lvl])[sampled_neg_mask]).mean()
                elif lvl == num_lvl-1:
                    multi_lvl_loss += -(multi_lvl_cos_seg[lvl])[pos_mask].mean() + torch.relu(torch.max(multi_lvl_cos_seg[lvl], coarse_mask_on_fine_cos_seg[lvl-1])[sampled_neg_mask]).mean()
                else:
                    multi_lvl_loss += -torch.min(multi_lvl_cos_seg[lvl], fine_mask_on_coarse_cos_seg[lvl])[pos_mask].mean() + torch.relu(torch.max(multi_lvl_cos_seg[lvl], coarse_mask_on_fine_cos_seg[lvl-1])[sampled_neg_mask]).mean()
        else:
            pos_mask = multi_lvl_masks[0] == 1
            neg_mask = multi_lvl_masks[0] == 0

            neg_sample_rate = pos_mask.sum(dim = (0,1)) / neg_mask.sum(dim = (0,1))
            random_num = torch.rand_like(multi_lvl_cos_seg[0])
            sampled_neg_mask = torch.logical_and(neg_mask, random_num < neg_sample_rate)
            sampled_neg_mask = torch.logical_or(sampled_neg_mask, torch.logical_and(multi_lvl_cos_seg[0] > 0.5, neg_mask))

            multi_lvl_loss += -(multi_lvl_cos_seg[0])[pos_mask].mean() + torch.relu((multi_lvl_cos_seg[0])[sampled_neg_mask]).mean()

        loss = multi_lvl_loss + rendered_feature_norm_reg

        # VODA
        l_direct = torch.zeros((), device="cuda")
        if args.gather_weight > 0 and iteration % args.gather_interval == 0:
            l_direct = direct_loss(feature_gaussians, viewpoint_cam, feature_map)

        l_push = torch.zeros((), device="cuda")
        if args.push_weight > 0:
            mask_ids = viewpoint_cam.original_masks[channels[-1]].cuda().float()
            mask_ids = F.interpolate(mask_ids[None, None], feature_map.shape[-2:], mode='nearest')[0, 0].long()
            l_push = push_loss(feature_map, mask_ids, args.push_pairs, args.push_margin)

        loss = loss + args.gather_weight * l_direct + args.push_weight * l_push

        with torch.no_grad():
            multi_lvl_cos_seg = torch.cat(multi_lvl_cos_seg, dim = -1)
            multi_lvl_lbl = torch.cat(multi_lvl_masks, dim = -1)
            cosine_pos = multi_lvl_cos_seg[multi_lvl_lbl == 1].mean()
            cosine_neg = multi_lvl_cos_seg[multi_lvl_lbl == 0].mean()

        loss.backward()

        feature_gaussians.optimizer.step()
        feature_gaussians.optimizer.zero_grad(set_to_none = True)

        if iteration % 10 == 0:
            progress_bar.set_postfix({
                "RFN": f"{rendered_feature_norm.item():.{3}f}",
                "Pos cos": f"{cosine_pos.item():.{3}f}",
                "Neg cos": f"{cosine_neg.item():.{3}f}",
                "Direct": f"{l_direct.item():.{3}f}",
                "Push": f"{l_push.item():.{3}f}",
                "Loss": f"{loss.item():.{3}f}",
            })
            progress_bar.update(10)

        if iteration in args.save_iterations:
            scene.save_feature(iteration, target = 'contrastive_feature', smooth_weights = None, smooth_type = None)

    scene.save_feature(iteration, target = 'contrastive_feature', smooth_weights = None, smooth_type = None)

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser, sentinel=True)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=np.random.randint(10000, 20000))
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--target', default='contrastive_feature', const='contrastive_feature', nargs='?', choices=['scene', 'seg', 'feature', 'coarse_seg_everything', 'contrastive_feature'])
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--downsample", action="store_true")
    parser.add_argument("--downsample_scale",default=2, type=int)
    # VODA, paper defaults (shared across baselines)
    parser.add_argument("--gather_weight", default=0.5, type=float, help="lambda_direct")
    parser.add_argument("--gather_interval", default=5, type=int, help="T_int")
    parser.add_argument("--push_weight", default=0.1, type=float, help="lambda_push")
    parser.add_argument("--push_margin", default=0.3, type=float, help="m")
    parser.add_argument("--push_pairs", default=512, type=int, help="|Q|")

    args = get_combined_args(parser, target_cfg_file = 'cfg_args')
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    training(lp.extract(args), op.extract(args), pp.extract(args), args.iteration, args)

    print("\nTraining complete.")
