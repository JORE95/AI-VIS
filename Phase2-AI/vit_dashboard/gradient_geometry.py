"""Keep gradient locations and annotated boxes in the same pixel coordinates."""

import numpy as np


def align_gradient_boxes(data):
    """Convert unmarked, edge-based boxes once, including older dashboard exports."""
    if data.get("bbox_pixel_centered", False):
        return data

    # Pixel centers run from 0 to 223. The top-left image edge is at (-0.5, -0.5).
    # Shift the origin only, retaining the width and height in pixels.
    boxes = np.asarray(data["bbox"], dtype=np.float64) - np.array([0.5, 0.5, 0, 0])
    center = boxes[:, :2] + boxes[:, 2:] / 2
    data.update(bbox=boxes, box_center=center)
    for key in ("peak", "centroid"):
        data[key + "_dist"] = np.linalg.norm(data[key] - center, axis=1)
    data["bbox_pixel_centered"] = np.array(True)
    return data
