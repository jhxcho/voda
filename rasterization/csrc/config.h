/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#pragma once

#define BLOCK_X 16
#define BLOCK_Y 16
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)

// Depth clustering (paper Eq. 3): a gap larger than
// tau = clip(VODA_GAMMA * median gap, VODA_TAU_MIN, VODA_TAU_MAX) splits a ray.
// Shared by all baselines in the paper.
#define VODA_GAMMA 15.0f
#define VODA_TAU_MIN 0.05f
#define VODA_TAU_MAX 1.0f

// Gaussians whose largest scale reaches this are left out of the clustering.
#define VODA_MAX_SCALE 0.5f

// Contributors kept per ray for clustering.
#define VODA_MAX_RAY_CONTRIBUTORS 256
