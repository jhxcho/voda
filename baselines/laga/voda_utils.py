"""Helpers shared by the VODA scripts for LaGa."""
import torch.nn.functional as F

# preprocess.py writes four SAM mask channels per view:
# 0 = default, 1 = small, 2 = medium, 3 = large. Mask ids are global across
# channels, so channel c holds ids (max id of channel c-1, max id of channel c].
MASK_SIZE_THRESH = 400
FEATURE_DIM = 32
# CLIP descriptors stored per decomposed object (full_mask_inference.py).
DESCRIPTORS_PER_OBJECT = 20


def mask_channels(source_path):
    """SAM channels used as LaGa's mask levels, finest first.

    LERF-style scenes use the three granularities, ScanNet the large
    (instance-level) channel alone and 3D-OVS the default channel alone.
    Training and scene decomposition must agree on this.
    """
    path = source_path.lower()
    if "scannet" in path:
        return [3]
    if "3dovs" in path:
        return [0]
    return [1, 2, 3]


def feature_split(num_levels):
    """Feature channels added per level; level l uses the first sum(split[:l+1])."""
    return [16, 8, 8] if num_levels == 3 else [FEATURE_DIM]


def mask_id_range(sam_masks, channel):
    """Inclusive range of the global mask ids stored in one SAM channel."""
    first = int(sam_masks[channel - 1].max().item()) + 1 if channel > 0 else 0
    return first, int(sam_masks[channel].max().item())


def level_masks(sam_masks, channels):
    """One-hot (H, W, M) masks for each requested SAM channel."""
    sam_masks = sam_masks.clone()
    sam_masks[sam_masks == -1] = -1000
    masks = []
    for ch in channels:
        ids = sam_masks[ch].clone()
        offset = sam_masks[ch - 1].int().max() + 1 if ch > 0 else 0
        ids -= offset - 1
        ids[ids < 0] = 0
        one_hot = F.one_hot(ids.long(), num_classes=ids.max().int().item() + 1)
        masks.append(one_hot[:, :, 1:].float())
    return masks
