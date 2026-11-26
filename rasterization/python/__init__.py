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

import math

import torch

from . import _C


@torch.no_grad()
def gather_targets(feature_map, means3D, opacities, scales, rotations, viewmatrix, projmatrix, fovx, fovy):
    """Per-Gaussian VODA targets for one view (paper Eq. 3-5).

    Splits the contributors of every pixel at large depth gaps, selects the
    cluster with the largest total contribution, and gathers `feature_map` back
    onto the Gaussians of each selected cluster as an alpha-weighted average.

    Args:
        feature_map: (C, H, W) rendered feature map supplying the targets.
        means3D: (P, 3). opacities: (P, 1), activated.
        scales: (P, 3), activated. rotations: (P, 4), normalized quaternions.
        viewmatrix, projmatrix: (4, 4) camera matrices as stored by 3DGS cameras
            (world_view_transform, full_proj_transform).
        fovx, fovy: field of view in radians.

    Returns:
        targets: (P, C), zero for Gaussians never selected.
        selected: (P,) bool, the Gaussians that received a target.
    """
    target_sum, weight_sum = _C.gather(
        feature_map.float(), means3D, opacities, scales, rotations, viewmatrix, projmatrix,
        math.tan(fovx * 0.5), math.tan(fovy * 0.5))
    selected = weight_sum > 0
    targets = torch.zeros_like(target_sum.T)
    targets[selected] = (target_sum[:, selected] / weight_sum[selected]).T
    return targets, selected
