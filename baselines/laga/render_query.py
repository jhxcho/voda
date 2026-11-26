"""Render a text query: the selected Gaussians, their 2D mask and the scene without them.

    python render_query.py -m <model> --query "red apple" ["green apple" ...] [--views <name> ...] [--stride N]

Views default to every camera of the scene (train and test), optionally
subsampled with --stride. For each query, writes

    <model>/point_cloud/iteration_<N>/query_renders/<query>/
        mask/<view>.png            2D mask of the selection
        segmentation/<view>.png    the selected Gaussians alone, on white
        removal/<view>.png         the scene without the selected Gaussians
        selection.npy              per-Gaussian selection in [0, 1]

and the unmodified scene once to query_renders/rgb/<view>.png.
Run full_mask_inference.py first.
"""
import os
from argparse import ArgumentParser

import numpy as np

from arguments import ModelParams, PipelineParams, get_combined_args
from query import QueryModel, clip_path_arg, save


def main():
    parser = ArgumentParser(description="Render text-query selections")
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--query", nargs="+", required=True)
    parser.add_argument("--views", nargs="+", default=[], help="camera image names (default: all)")
    parser.add_argument("--stride", default=1, type=int, help="keep every N-th view")
    parser.add_argument("--feature_iteration", default=30000, type=int)
    clip_path_arg(parser)
    args = get_combined_args(parser, target_cfg_file='cfg_args')

    pipe = pipeline_params.extract(args)
    model = QueryModel(model_params.extract(args), args.feature_iteration, args.clip_path)

    views = args.views or sorted(model.cameras)
    missing = [v for v in views if v not in model.cameras]
    if missing:
        raise SystemExit(f"Views not found in the scene: {missing}")
    views = views[::args.stride]

    out = os.path.join(model.feature_dir, 'query_renders')
    for view in views:
        save(model.render_rgb(model.cameras[view], pipe), out, 'rgb', f'{view}.png')

    for prompt in args.query:
        selection = model.select(prompt)
        query_dir = os.path.join(out, prompt)
        os.makedirs(query_dir, exist_ok=True)
        np.save(os.path.join(query_dir, 'selection.npy'), selection.cpu().numpy())
        for view in views:
            camera = model.cameras[view]
            save(model.render_mask(camera, selection, pipe).astype(np.uint8) * 255, query_dir, 'mask', f'{view}.png')
            save(model.render_segmentation(camera, selection, pipe), query_dir, 'segmentation', f'{view}.png')
            save(model.render_removal(camera, selection, pipe), query_dir, 'removal', f'{view}.png')
        print(f"{prompt}: {int((selection > 0.5).sum())} Gaussians selected, {len(views)} views -> {query_dir}")


if __name__ == "__main__":
    main()
