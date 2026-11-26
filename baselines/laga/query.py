"""LaGa's text query: select Gaussians for a prompt and render the selection.

Shared by eval_lerf.py and render_query.py. Needs the outputs of
full_mask_inference.py.
"""
import os

import numpy as np
import torch
from PIL import Image
from pytorch3d.ops import knn_points

from clip_utils import get_relevancy_cosine
from clip_utils.clip_utils import load_clip, OpenCLIPNetworkConfig
from gaussian_renderer import render
from scene import Scene, GaussianModel, FeatureGaussianModel
from utils.sh_utils import SH2RGB
from voda_utils import DESCRIPTORS_PER_OBJECT, FEATURE_DIM

COSINE_THRESH = 0.23
SCORE_THRESH = 0.6


def bilateral_filter(points, scores, colors, neighbors, spatial_sigma, score_sigma, color_sigma):
    """Smooth per-Gaussian scores over KNN neighbors, weighted by distance, score and color."""
    w_spatial = torch.exp(-(points[neighbors] - points[:, None]).norm(dim=2) ** 2 / (2 * spatial_sigma ** 2))
    w_score = torch.exp(-(scores[:, None] - scores[neighbors]) ** 2 / (2 * score_sigma ** 2))
    w_color = torch.exp(-(colors[neighbors] - colors[:, None]).norm(dim=2) ** 2 / (2 * color_sigma ** 2))
    w = w_spatial * (w_score * w_color)
    w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
    return (w * scores[neighbors]).sum(dim=1)


@torch.no_grad()
def select(prompt, clip_model, descriptors, descriptor_weights, seg_scores, points, colors, neighbors):
    """LaGa's text query: a 0/1 selection over the Gaussians."""
    point_scores, best_cosine = 0, []
    for lvl in range(len(descriptors)):
        rel, pos, _ = get_relevancy_cosine(clip_model, torch.nn.functional.normalize(descriptors[lvl].cuda(), dim=-1), prompt)
        object_scores, best = (rel * descriptor_weights[lvl]).reshape(-1, DESCRIPTORS_PER_OBJECT).max(dim=1)
        best_pos = pos.reshape(-1, DESCRIPTORS_PER_OBJECT)[torch.arange(len(best)), best]

        point_object = seg_scores[lvl].argmax(dim=-1)
        best_cosine.append(best_pos[point_object])
        point_scores = point_scores + object_scores.clamp(min=0)[point_object]
    point_scores = (point_scores / len(descriptors)).cpu().numpy()
    best_cosine = torch.stack(best_cosine).max(dim=0)[0].cpu().numpy()

    # Drop the bottom quartile before min-max normalization, for stability.
    point_scores = np.clip(point_scores, np.quantile(point_scores, 0.25), 1e9)
    point_scores = point_scores - point_scores.min()
    point_scores = point_scores / point_scores.max()
    point_scores[best_cosine < COSINE_THRESH] = 0
    selected = torch.from_numpy((point_scores >= SCORE_THRESH).astype(np.float32)).cuda()
    return bilateral_filter(points, selected, colors, neighbors, 0.5, 500, 500)


class QueryModel:
    """A trained scene with its decomposition, ready for text queries."""

    def __init__(self, dataset, feature_iteration, clip_path):
        self.scene_gaussians = GaussianModel(dataset.sh_degree)
        self.feature_gaussians = FeatureGaussianModel(FEATURE_DIM)
        self.scene = Scene(dataset, self.scene_gaussians, self.feature_gaussians, load_iteration=-1,
                           feature_load_iteration=feature_iteration, shuffle=False,
                           mode='eval', target='contrastive_feature')

        self.feature_dir = os.path.join(dataset.model_path, 'point_cloud', f'iteration_{feature_iteration}')
        self.descriptors = torch.load(os.path.join(self.feature_dir, 'multi_lvl_cluster_features.pth'))
        self.descriptor_weights = torch.load(os.path.join(self.feature_dir, 'multi_lvl_cluster_feature_weights.pth'))
        self.seg_scores = torch.load(os.path.join(self.feature_dir, 'multi_lvl_seg_scores.pth'))

        clip_config = OpenCLIPNetworkConfig()
        clip_config.clip_model_pretrained = clip_path
        self.clip_model = load_clip(clip_config)
        self.clip_model.eval()

        self.points = self.feature_gaussians.get_xyz
        self.colors = torch.clip(SH2RGB(self.scene_gaussians._features_dc.squeeze()), 0, 1)
        self.neighbors = knn_points(self.points[None], self.points[None], K=16, return_nn=False).idx[0]
        self.cameras = {c.image_name: c for c in list(self.scene.getTrainCameras()) + list(self.scene.getTestCameras())}

    def select(self, prompt):
        """Per-Gaussian selection in [0, 1] for a text query."""
        return select(prompt, self.clip_model, self.descriptors, self.descriptor_weights, self.seg_scores,
                      self.points, self.colors, self.neighbors)

    @torch.no_grad()
    def render_mask(self, camera, selection, pipe):
        """2D mask of the selected Gaussians, rendered with the feature Gaussians' geometry."""
        override = selection[:, None].repeat(1, 3)
        rendered = render(camera, self.feature_gaussians, pipe, torch.zeros(3, device="cuda"),
                          override_color=override, override_mask=override[:, :1])['render']
        return (rendered[0] > 0.5).cpu().numpy()

    @torch.no_grad()
    def render_rgb(self, camera, pipe, hidden=None, background=None):
        """RGB render of the scene, with the Gaussians in `hidden` left out."""
        bg = torch.zeros(3, device="cuda") if background is None else background
        return to_image(render(camera, self.scene_gaussians, pipe, bg, filtered_mask=hidden)['render'])

    def render_segmentation(self, camera, selection, pipe):
        """Only the selected Gaussians, on white."""
        return self.render_rgb(camera, pipe, hidden=selection <= 0.5, background=torch.ones(3, device="cuda"))

    def render_removal(self, camera, selection, pipe):
        """The scene without the selected Gaussians."""
        return self.render_rgb(camera, pipe, hidden=selection > 0.5)


def to_image(t):
    return (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def clip_path_arg(parser):
    parser.add_argument("--clip_path", default=os.environ.get(
        "VODA_CLIP_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "clip_ckpt", "open_clip_pytorch_model.bin")))


def save(array, *path):
    os.makedirs(os.path.dirname(os.path.join(*path)), exist_ok=True)
    Image.fromarray(array).save(os.path.join(*path))
