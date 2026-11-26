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

// VODA's depth-aware gather (paper Eq. 3-5).
//
// 1. preprocess, duplicateWithKeys, identifyTileRanges: project and tile-sort
//    the Gaussians front to back, as in the 3DGS rasterizer.
// 2. clusterRays: per pixel, split the contributors at large depth gaps and
//    keep the depth range of the cluster with the largest total contribution.
// 3. gatherTargets: pull each pixel's feature back onto the Gaussians of its
//    selected cluster, accumulating the alpha-weighted sum and the alpha total.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cub/cub.cuh>

#include "config.h"
#include "projection.cuh"

namespace cg = cooperative_groups;

// ---------------------------------------------------------------------------
// 1. Projection and tile sorting
// ---------------------------------------------------------------------------

__global__ void preprocess(
	int P, int W, int H,
	const float* __restrict__ means3D,
	const glm::vec3* __restrict__ scales,
	const glm::vec4* __restrict__ rotations,
	const float* __restrict__ opacities,
	const float* __restrict__ viewmatrix,
	const float* __restrict__ projmatrix,
	float tan_fovx, float tan_fovy,
	float focal_x, float focal_y,
	dim3 grid,
	int* __restrict__ radii,
	float2* __restrict__ means2D,
	float* __restrict__ depths,
	float4* __restrict__ conic_opacity,
	uint32_t* __restrict__ tiles_touched)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	radii[idx] = 0;
	tiles_touched[idx] = 0;

	float3 p_orig = { means3D[3 * idx], means3D[3 * idx + 1], means3D[3 * idx + 2] };
	float3 p_view = transformPoint4x3(p_orig, viewmatrix);
	if (p_view.z <= 0.2f)
		return;

	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

	float cov3D[6];
	computeCov3D(scales[idx], rotations[idx], cov3D);
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);

	// Low-pass filter of 3DGS (no antialiasing compensation).
	cov.x += 0.3f;
	cov.z += 0.3f;
	const float det = cov.x * cov.z - cov.y * cov.y;
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
	uint2 rect_min, rect_max;
	getRect(point_image, my_radius, rect_min, rect_max, grid);
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;

	depths[idx] = p_view.z;
	radii[idx] = my_radius;
	means2D[idx] = point_image;
	conic_opacity[idx] = { conic.x, conic.y, conic.z, opacities[idx] };
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

// One (tile | depth) key per tile a Gaussian touches.
__global__ void duplicateWithKeys(
	int P,
	const float2* __restrict__ means2D,
	const float* __restrict__ depths,
	const uint32_t* __restrict__ offsets,
	const int* __restrict__ radii,
	dim3 grid,
	uint64_t* __restrict__ keys,
	uint32_t* __restrict__ values)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || radii[idx] <= 0)
		return;

	uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
	uint2 rect_min, rect_max;
	getRect(means2D[idx], radii[idx], rect_min, rect_max, grid);
	for (int y = rect_min.y; y < rect_max.y; y++)
	{
		for (int x = rect_min.x; x < rect_max.x; x++)
		{
			uint64_t key = y * grid.x + x;
			key <<= 32;
			key |= *((uint32_t*)&depths[idx]);
			keys[off] = key;
			values[off] = idx;
			off++;
		}
	}
}

// Start and end of each tile's run in the sorted list.
__global__ void identifyTileRanges(int L, const uint64_t* __restrict__ keys, uint2* __restrict__ ranges)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;

	uint32_t currtile = keys[idx] >> 32;
	if (idx == 0)
		ranges[currtile].x = 0;
	else
	{
		uint32_t prevtile = keys[idx - 1] >> 32;
		if (currtile != prevtile)
		{
			ranges[prevtile].y = idx;
			ranges[currtile].x = idx;
		}
	}
	if (idx == L - 1)
		ranges[currtile].y = L;
}

// Number of bits needed for a tile index.
static uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// ---------------------------------------------------------------------------
// 2. Depth clustering
// ---------------------------------------------------------------------------

__device__ float computeMedian(float* arr, int n)
{
	for (int i = 0; i < n - 1; i++)
		for (int j = 0; j < n - i - 1; j++)
			if (arr[j] > arr[j + 1])
			{
				float temp = arr[j];
				arr[j] = arr[j + 1];
				arr[j + 1] = temp;
			}
	if (n % 2 == 0)
		return (arr[n / 2 - 1] + arr[n / 2]) / 2.0f;
	return arr[n / 2];
}

// tau of paper Eq. 3 for a ray with depth-sorted contributors.
__device__ float gapThreshold(const float* depths, int count)
{
	if (count < 2)
		return VODA_TAU_MIN;
	float gaps[VODA_MAX_RAY_CONTRIBUTORS];
	int n = 0;
	for (int i = 1; i < count; i++)
	{
		float gap = depths[i] - depths[i - 1];
		if (gap > 1e-5f)
			gaps[n++] = gap;
	}
	if (n == 0)
		return VODA_TAU_MIN;
	return fmaxf(VODA_TAU_MIN, fminf(VODA_TAU_MAX, computeMedian(gaps, n) * VODA_GAMMA));
}

// Collects every contributor along the ray (no early termination), splits them
// at gaps above tau and writes the depth range of the cluster with the largest
// total contribution T * alpha (Eq. 4), or -1 when the ray hits nothing.
__global__ void __launch_bounds__(BLOCK_SIZE)
clusterRays(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ means2D,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ depths,
	const glm::vec3* __restrict__ scales,
	float2* __restrict__ depth_range)
{
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	bool inside = pix.x < W && pix.y < H;
	bool done = !inside;

	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	float ray_depths[VODA_MAX_RAY_CONTRIBUTORS];
	float ray_weights[VODA_MAX_RAY_CONTRIBUTORS];
	int ray_count = 0;
	float T = 1.0f;

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		if (__syncthreads_count(done) == BLOCK_SIZE)
			break;

		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = means2D[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			int id = collected_id[j];
			glm::vec3 s = scales[id];
			if (fmaxf(fmaxf(s.x, s.y), s.z) >= VODA_MAX_SCALE)
				continue;

			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;

			float next_T = T * (1 - alpha);
			if (ray_count < VODA_MAX_RAY_CONTRIBUTORS)
			{
				ray_depths[ray_count] = depths[id];
				ray_weights[ray_count] = T - next_T;
				ray_count++;
			}
			T = next_T;
		}
	}

	if (!inside)
		return;
	if (ray_count == 0)
	{
		depth_range[pix_id] = { -1.0f, -1.0f };
		return;
	}

	// One sweep over the depth-sorted contributors; ties keep the nearer cluster.
	float tau = gapThreshold(ray_depths, ray_count);
	float best_start = 0.0f, best_end = 0.0f, best_weight = -1.0f;
	float cur_start = ray_depths[0], cur_end = ray_depths[0], cur_weight = ray_weights[0];
	for (int k = 1; k < ray_count; k++)
	{
		if (ray_depths[k] - ray_depths[k - 1] < tau)
		{
			cur_end = ray_depths[k];
			cur_weight += ray_weights[k];
			continue;
		}
		if (cur_weight > best_weight)
		{
			best_start = cur_start; best_end = cur_end; best_weight = cur_weight;
		}
		cur_start = cur_end = ray_depths[k];
		cur_weight = ray_weights[k];
	}
	if (cur_weight > best_weight)
	{
		best_start = cur_start; best_end = cur_end;
	}
	depth_range[pix_id] = { best_start, best_end };
}

// ---------------------------------------------------------------------------
// 3. Gather
// ---------------------------------------------------------------------------

// For every Gaussian in a pixel's selected cluster (depth inside the range,
// alpha >= 1/255): targets += alpha * feature(pixel), weights += alpha.
__global__ void __launch_bounds__(BLOCK_SIZE)
gatherTargets(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H, int C, int P,
	const float2* __restrict__ means2D,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ depths,
	const float2* __restrict__ depth_range,
	const float* __restrict__ feature_map,  // (C, H, W)
	float* __restrict__ targets,            // (C, P)
	float* __restrict__ weights)            // (P)
{
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	bool inside = pix.x < W && pix.y < H;
	float2 z_range = inside ? depth_range[pix_id] : make_float2(-1.0f, -1.0f);
	bool done = z_range.x < 0.0f;

	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		if (__syncthreads_count(done) == BLOCK_SIZE)
			break;

		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = means2D[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			int id = collected_id[j];
			float z = depths[id];
			if (z < z_range.x || z > z_range.y)
				continue;

			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;

			for (int ch = 0; ch < C; ch++)
				atomicAdd(&targets[ch * P + id], feature_map[ch * H * W + pix_id] * alpha);
			atomicAdd(&weights[id], alpha);
		}
	}
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------

template <typename T>
static T* ptr(torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

std::tuple<torch::Tensor, torch::Tensor> gather(
	const torch::Tensor& feature_map,
	const torch::Tensor& means3D,
	const torch::Tensor& opacities,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	float tan_fovx, float tan_fovy)
{
	TORCH_CHECK(feature_map.is_cuda() && feature_map.dim() == 3, "feature_map must be a (C, H, W) CUDA tensor");
	TORCH_CHECK(means3D.dim() == 2 && means3D.size(1) == 3, "means3D must be (P, 3)");
	for (const auto* t : { &feature_map, &means3D, &opacities, &scales, &rotations, &viewmatrix, &projmatrix })
		TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kFloat32, "all tensors must be float32 CUDA tensors");

	const int C = feature_map.size(0), H = feature_map.size(1), W = feature_map.size(2);
	const int P = means3D.size(0);
	auto fopts = means3D.options().dtype(torch::kFloat32);
	auto iopts = means3D.options().dtype(torch::kInt32);
	auto lopts = means3D.options().dtype(torch::kInt64);
	auto bopts = means3D.options().dtype(torch::kUInt8);

	torch::Tensor targets = torch::zeros({C, P}, fopts);
	torch::Tensor weights = torch::zeros({P}, fopts);
	if (P == 0)
		return { targets, weights };

	torch::Tensor fmap = feature_map.contiguous(), xyz = means3D.contiguous(), opa = opacities.contiguous();
	torch::Tensor scl = scales.contiguous(), rot = rotations.contiguous();
	torch::Tensor view = viewmatrix.contiguous(), proj = projmatrix.contiguous();

	const dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
	const dim3 block(BLOCK_X, BLOCK_Y, 1);
	const float focal_x = W / (2.0f * tan_fovx);
	const float focal_y = H / (2.0f * tan_fovy);

	// 1. Projection and tile sorting.
	torch::Tensor radii = torch::empty({P}, iopts);
	torch::Tensor means2D = torch::empty({P, 2}, fopts);
	torch::Tensor depths = torch::empty({P}, fopts);
	torch::Tensor conic_opacity = torch::empty({P, 4}, fopts);
	torch::Tensor tiles_touched = torch::empty({P}, iopts);
	torch::Tensor offsets = torch::empty({P}, iopts);

	preprocess<<<(P + 255) / 256, 256>>>(
		P, W, H, ptr<float>(xyz), ptr<glm::vec3>(scl), ptr<glm::vec4>(rot), ptr<float>(opa),
		ptr<float>(view), ptr<float>(proj), tan_fovx, tan_fovy, focal_x, focal_y, tile_grid,
		ptr<int>(radii), ptr<float2>(means2D), ptr<float>(depths), ptr<float4>(conic_opacity), ptr<uint32_t>(tiles_touched));
	C10_CUDA_KERNEL_LAUNCH_CHECK();

	size_t scan_bytes = 0;
	cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, ptr<uint32_t>(tiles_touched), ptr<uint32_t>(offsets), P);
	torch::Tensor scan_space = torch::empty({(int64_t)scan_bytes}, bopts);
	cub::DeviceScan::InclusiveSum(scan_space.data_ptr(), scan_bytes, ptr<uint32_t>(tiles_touched), ptr<uint32_t>(offsets), P);
	const int R = offsets[P - 1].item<int>();

	torch::Tensor ranges = torch::zeros({tile_grid.x * tile_grid.y, 2}, iopts);
	torch::Tensor keys_unsorted = torch::empty({R}, lopts), keys = torch::empty({R}, lopts);
	torch::Tensor values_unsorted = torch::empty({R}, iopts), point_list = torch::empty({R}, iopts);
	if (R > 0)
	{
		duplicateWithKeys<<<(P + 255) / 256, 256>>>(
			P, ptr<float2>(means2D), ptr<float>(depths), ptr<uint32_t>(offsets), ptr<int>(radii), tile_grid,
			ptr<uint64_t>(keys_unsorted), ptr<uint32_t>(values_unsorted));
		C10_CUDA_KERNEL_LAUNCH_CHECK();

		const int end_bit = 32 + getHigherMsb(tile_grid.x * tile_grid.y);
		size_t sort_bytes = 0;
		cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes,
			ptr<uint64_t>(keys_unsorted), ptr<uint64_t>(keys), ptr<uint32_t>(values_unsorted), ptr<uint32_t>(point_list), R, 0, end_bit);
		torch::Tensor sort_space = torch::empty({(int64_t)sort_bytes}, bopts);
		cub::DeviceRadixSort::SortPairs(sort_space.data_ptr(), sort_bytes,
			ptr<uint64_t>(keys_unsorted), ptr<uint64_t>(keys), ptr<uint32_t>(values_unsorted), ptr<uint32_t>(point_list), R, 0, end_bit);

		identifyTileRanges<<<(R + 255) / 256, 256>>>(R, ptr<uint64_t>(keys), ptr<uint2>(ranges));
		C10_CUDA_KERNEL_LAUNCH_CHECK();
	}

	// 2. Depth clustering.
	torch::Tensor depth_range = torch::empty({H * W, 2}, fopts);
	clusterRays<<<tile_grid, block>>>(
		ptr<uint2>(ranges), ptr<uint32_t>(point_list), W, H,
		ptr<float2>(means2D), ptr<float4>(conic_opacity), ptr<float>(depths), ptr<glm::vec3>(scl),
		ptr<float2>(depth_range));
	C10_CUDA_KERNEL_LAUNCH_CHECK();

	// 3. Gather.
	gatherTargets<<<tile_grid, block>>>(
		ptr<uint2>(ranges), ptr<uint32_t>(point_list), W, H, C, P,
		ptr<float2>(means2D), ptr<float4>(conic_opacity), ptr<float>(depths), ptr<float2>(depth_range),
		ptr<float>(fmap), ptr<float>(targets), ptr<float>(weights));
	C10_CUDA_KERNEL_LAUNCH_CHECK();

	return { targets, weights };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
	m.def("gather", &gather, "VODA depth-aware gather (paper Eq. 3-5)");
}
