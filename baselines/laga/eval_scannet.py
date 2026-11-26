"""Text-query 3D semantic segmentation on ScanNet (paper Table 2).

Every Gaussian takes the class whose text query it matches best, and the
per-Gaussian labels are scored against the ScanNet point-cloud labels for the
19-, 15- and 10-class splits. ScanNet Gaussians are initialized from the
labelled point cloud with densification off (get_scannet_scene.sh), so the two
correspond one to one. Run full_mask_inference.py first.

    python eval_scannet.py -m <model> --scannet_root <scannet_v2>
"""
import json
import os
from argparse import ArgumentParser

import numpy as np
import torch
from plyfile import PlyData

from arguments import ModelParams, get_combined_args
from clip_utils import get_relevancy_cosine
from query import QueryModel, clip_path_arg
from voda_utils import DESCRIPTORS_PER_OBJECT

COSINE_THRESH = 0.21
MIN_OPACITY = 0.1

NYU40 = {
    1: "wall", 2: "floor", 3: "cabinet", 4: "bed", 5: "chair", 6: "sofa", 7: "table",
    8: "door", 9: "window", 10: "bookshelf", 11: "picture", 12: "counter", 14: "desk",
    16: "curtain", 24: "refrigerator", 28: "showercurtain", 33: "toilet", 34: "sink",
    36: "bathtub",
}
CLASS_SPLITS = {
    19: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36],
    15: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 33, 34],
    10: [1, 2, 4, 5, 6, 7, 8, 9, 10, 33],
}


def class_scores(clip_model, descriptors, descriptor_weights, seg_scores, names):
    """(N, num_classes) per-Gaussian relevance, zeroed where no descriptor is close enough."""
    num_lvl = len(descriptors)
    scores, cosines = [], []
    for name in names:
        point_scores, best_cosine = 0, []
        for lvl in range(num_lvl):
            rel, pos, _ = get_relevancy_cosine(clip_model, descriptors[lvl].cuda(), name)
            object_scores, best = (rel.squeeze() * descriptor_weights[lvl]).reshape(-1, DESCRIPTORS_PER_OBJECT).max(dim=1)
            best_pos = pos.reshape(-1, DESCRIPTORS_PER_OBJECT)[torch.arange(len(best)), best]
            point_object = seg_scores[lvl].argmax(dim=-1)
            best_cosine.append(best_pos[point_object])
            point_scores = point_scores + object_scores[point_object]
        scores.append(point_scores / num_lvl)
        cosines.append(torch.stack(best_cosine, -1).max(dim=-1)[0])
    scores, cosines = torch.stack(scores, -1), torch.stack(cosines, -1)
    scores[cosines < COSINE_THRESH] = 0
    return scores


def bilateral_filter(points, scores, colors, neighbors, sigma=0.5):
    """Smooth (N, K) class scores over KNN neighbors, weighted by distance, scores and color."""
    w_spatial = torch.exp(-(points[neighbors] - points[:, None]).norm(dim=2) ** 2 / (2 * sigma ** 2))
    w_score = torch.exp(-(scores[neighbors] - scores[:, None]).norm(dim=2) ** 2 / (2 * sigma ** 2))
    w_color = torch.exp(-(colors[neighbors] - colors[:, None]).norm(dim=2) ** 2 / (2 * sigma ** 2))
    w = w_spatial * w_score * w_color
    w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
    return (w[..., None] * scores[neighbors]).sum(dim=1)


def segmentation_metrics(gt, pred):
    """mIoU and mean class accuracy over the classes present in gt (0 = ignored)."""
    pred = pred.clone()
    pred[gt == 0] = 0
    ious, accs = [], []
    for c in torch.unique(gt):
        if c == 0:
            continue
        inter = ((gt == c) & (pred == c)).sum().item()
        ious.append(inter / ((gt == c) | (pred == c)).sum().item())
        accs.append(inter / ((gt == c).sum().item() + 1e-8))
    return float(np.mean(ious)), float(np.mean(accs))


@torch.no_grad()
def main():
    parser = ArgumentParser(description="ScanNet evaluation")
    model_params = ModelParams(parser, sentinel=True)
    parser.add_argument("--scannet_root", default=os.environ.get("VODA_SCANNET_ROOT"),
                        help="ScanNet v2 root holding scans/<scene>/<scene>_vh_clean_2.labels.ply")
    parser.add_argument("--feature_iteration", default=30000, type=int)
    clip_path_arg(parser)
    args = get_combined_args(parser, target_cfg_file='cfg_args')
    if not args.scannet_root:
        parser.error("pass --scannet_root or set VODA_SCANNET_ROOT")

    dataset = model_params.extract(args)
    scan = os.path.basename(dataset.source_path.rstrip('/'))
    model = QueryModel(dataset, args.feature_iteration, args.clip_path)

    labels = PlyData.read(os.path.join(args.scannet_root, 'scans', scan, f'{scan}_vh_clean_2.labels.ply'))['vertex']['label']
    if len(labels) != len(model.points):
        raise SystemExit(f"{len(model.points)} Gaussians but {len(labels)} labelled points; "
                         "train the scene with --densify_until_iter -1 (get_scannet_scene.sh)")
    ignored = model.feature_gaussians.get_opacity.squeeze() < MIN_OPACITY

    print(f"{scan}")
    results = {}
    for num_classes in (19, 15, 10):
        ids = CLASS_SPLITS[num_classes]
        gt = np.zeros_like(labels)
        for new, orig in enumerate(ids, start=1):
            gt[labels == orig] = new
        gt = torch.from_numpy(gt.astype(np.int64)).cuda()
        gt[ignored] = 0

        scores = class_scores(model.clip_model, model.descriptors, model.descriptor_weights, model.seg_scores,
                              [NYU40[i] for i in ids])
        scores = bilateral_filter(model.points, scores, model.colors, model.neighbors)
        best, pred = scores.max(dim=-1)
        pred = pred + 1
        pred[best == 0] = 0

        miou, macc = segmentation_metrics(gt.cpu(), pred.cpu())
        results[num_classes] = {"mIoU": miou, "mAcc": macc}
        print(f"  {num_classes} classes: mIoU {miou * 100:.2f} | mAcc {macc * 100:.2f}")

    with open(os.path.join(model.feature_dir, 'scannet_results.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
