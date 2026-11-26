"""Smoke test for the voda_rasterization build: python test.py"""
import math

import torch
from voda_rasterization import gather_targets


def camera(fov):
    """Camera at the origin looking down +z, in the 3DGS (transposed) convention."""
    near, far = 0.01, 100.0
    t = math.tan(fov * 0.5)
    proj = torch.zeros(4, 4, device="cuda")
    proj[0, 0] = proj[1, 1] = 1.0 / t
    proj[2, 2] = far / (far - near)
    proj[2, 3] = -(far * near) / (far - near)
    proj[3, 2] = 1.0
    view = torch.eye(4, device="cuda")
    return view.T.contiguous(), (proj @ view).T.contiguous()


def main():
    torch.manual_seed(0)
    P, C, H, W, fov = 2000, 32, 64, 64, math.radians(60.0)
    xyz = torch.randn(P, 3, device="cuda") * 0.3
    xyz[:, 2] += 4.0
    opacity = torch.full((P, 1), 0.6, device="cuda")
    scales = torch.full((P, 3), 0.03, device="cuda")
    rots = torch.zeros(P, 4, device="cuda")
    rots[:, 0] = 1.0
    view, proj = camera(fov)

    # A constant feature map must come back unchanged on every selected Gaussian.
    feature = torch.randn(C, device="cuda")
    feature_map = feature[:, None, None].expand(C, H, W).contiguous()
    targets, selected = gather_targets(feature_map, xyz, opacity, scales, rots, view, proj, fov, fov)

    n = int(selected.sum())
    print(f"{n}/{P} Gaussians received a target")
    assert targets.shape == (P, C)
    assert 0 < n < P, "expected some, but not all, Gaussians to be selected"
    assert (targets[~selected] == 0).all()
    assert torch.allclose(targets[selected], feature.expand(n, C), atol=1e-4)
    print("OK")


if __name__ == "__main__":
    main()
