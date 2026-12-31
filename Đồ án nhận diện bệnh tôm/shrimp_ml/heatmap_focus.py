"""Coarse, image-relative description of the strongest heatmap region."""

import numpy as np


def describe_focus(heat: np.ndarray) -> str | None:
    """Name the 3x3 image tile with the highest mean normalized response.

    This is an explanation of model behavior, never an anatomical or disease
    localization claim. A diffuse map is left undescribed.
    """
    values = np.asarray(heat, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all() or values.size == 0:
        return None
    height, width = values.shape
    if height < 3 or width < 3 or float(values.max()) <= 1e-12:
        return None
    rows = np.array_split(np.arange(height), 3)
    columns = np.array_split(np.arange(width), 3)
    means = np.array([[values[np.ix_(row, column)].mean() for column in columns]
                      for row in rows])
    best = np.unravel_index(int(means.argmax()), means.shape)
    if float(means[best]) < float(values.mean()) * 1.25:
        return None
    vertical = ("phía trên", "ở giữa", "phía dưới")
    horizontal = ("bên trái", "ở giữa", "bên phải")
    if best == (1, 1):
        return "vùng giữa ảnh"
    if best[0] == 1:
        return f"vùng giữa, {horizontal[best[1]]} ảnh"
    if best[1] == 1:
        return f"{vertical[best[0]]}, giữa ảnh"
    return f"{vertical[best[0]]} {horizontal[best[1]]} ảnh"
