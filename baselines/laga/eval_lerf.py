"""Open-vocabulary 3D object selection on LERF-OVS (paper Table 1).

For every annotated text query, selects Gaussians with LaGa's query procedure,
renders the selected set into each annotated view and compares the resulting
mask with the LangSplat ground truth. Queries and views are read from the
label directory. Run full_mask_inference.py first.

    python eval_lerf.py -m <model> --label_dir <lerf_ovs>/label/<scene> [--render]

--render also saves, for every evaluated mask, the selected Gaussians rendered
alone (segmentation) and the scene rendered without them (removal).
"""
import json
import os
from argparse import ArgumentParser

import numpy as np
from PIL import Image

from arguments import ModelParams, PipelineParams, get_combined_args
from query import QueryModel, clip_path_arg, save


def load_queries(label_dir):
    """{frame: [query, ...]} from <frame>/<frame>_<query>.png label files."""
    queries = {}
    for frame in sorted(os.listdir(label_dir)):
        if os.path.isdir(os.path.join(label_dir, frame)):
            queries[frame] = sorted(f[len(frame) + 1:-4] for f in os.listdir(os.path.join(label_dir, frame))
                                    if f.endswith('.png'))
    return queries


def iou(pred, gt):
    union = np.logical_or(pred, gt).sum()
    return np.logical_and(pred, gt).sum() / union if union else 0.0


def main():
    parser = ArgumentParser(description="LERF-OVS evaluation")
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--label_dir", required=True, help="<lerf_ovs>/label/<scene>")
    parser.add_argument("--feature_iteration", default=30000, type=int)
    parser.add_argument("--render", action="store_true", help="also save segmentation and removal renders")
    clip_path_arg(parser)
    args = get_combined_args(parser, target_cfg_file='cfg_args')

    pipe = pipeline_params.extract(args)
    model = QueryModel(model_params.extract(args), args.feature_iteration, args.clip_path)

    queries = load_queries(args.label_dir)
    missing = [f for f in queries if f not in model.cameras]
    if missing:
        raise SystemExit(f"Annotated views not found in the scene: {missing}")

    mask_dir = os.path.join(model.feature_dir, 'lerf_masks')
    render_dir = os.path.join(model.feature_dir, 'lerf_renders')
    if args.render:
        for frame in queries:
            save(model.render_rgb(model.cameras[frame], pipe), render_dir, 'rgb', f'{frame}.png')

    results = []
    for prompt in sorted({q for qs in queries.values() for q in qs}):
        selection = model.select(prompt)
        for frame, frame_queries in queries.items():
            if prompt not in frame_queries:
                continue
            camera, name = model.cameras[frame], f'{frame}_{prompt}.png'
            pred = model.render_mask(camera, selection, pipe)
            save(pred.astype(np.uint8) * 255, mask_dir, name)
            if args.render:
                save(model.render_segmentation(camera, selection, pipe), render_dir, 'segmentation', name)
                save(model.render_removal(camera, selection, pipe), render_dir, 'removal', name)

            gt_image = Image.open(os.path.join(args.label_dir, frame, name)).convert('L')
            gt = np.array(gt_image) > 10
            if pred.shape != gt.shape:
                pred = np.array(Image.fromarray(pred).resize(gt_image.size, Image.NEAREST))
            results.append({"frame": frame, "query": prompt, "iou": float(iou(pred, gt)),
                            "num_selected": int((selection > 0.5).sum())})
            print(f"{frame}  {prompt:<24s} IoU {results[-1]['iou']:.4f}")

    ious = np.array([r["iou"] for r in results])
    summary = {"mIoU": float(ious.mean()), "mAcc@0.25": float((ious > 0.25).mean()), "num_masks": len(ious)}
    with open(os.path.join(model.feature_dir, 'lerf_results.json'), 'w') as f:
        json.dump({"summary": summary, "per_mask": results}, f, indent=2)
    print(f"\nmIoU {summary['mIoU'] * 100:.2f} | mAcc@0.25 {summary['mAcc@0.25'] * 100:.2f} "
          f"over {len(ious)} masks")


if __name__ == "__main__":
    main()
