"""Pure NumPy projective geometry: DLT Homography, perspective warp & axis-aligned fallback."""

from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw

from .charset import RECT_CORNERS, RECT_H, RECT_W


def solve_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Solve 3x3 projective homography H such that dst ~ H @ src via Direct Linear Transform."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("Expected (4, 2) corner arrays")

    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros((8,), dtype=np.float64)
    for i in range(4):
        x, y = src[i]
        u, v = dst[i]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b[2 * i] = u
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b[2 * i + 1] = v

    h = np.linalg.solve(A, b)
    return np.array(
        [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]],
        dtype=np.float64,
    )


def apply_homography_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64)
    ones = np.ones((p.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([p, ones], axis=1) @ H.T
    return hom[:, :2] / np.clip(hom[:, 2:3], 1e-9, None)


def warp_perspective_pil(
    img: Image.Image,
    src_corners: np.ndarray,
    dst_corners: np.ndarray,
    out_size: Tuple[int, int],
    resample: int = Image.Resampling.BILINEAR,
) -> Image.Image:
    """Warp PIL image from src_corners -> dst_corners using inverse homography."""
    H_inv = solve_homography(dst_corners, src_corners)
    coeffs = (
        H_inv[0, 0], H_inv[0, 1], H_inv[0, 2],
        H_inv[1, 0], H_inv[1, 1], H_inv[1, 2],
        H_inv[2, 0], H_inv[2, 1],
    )
    return img.transform(out_size, Image.Transform.PERSPECTIVE, coeffs, resample=resample)


def rectify_plate(
    scene: Image.Image,
    corners_px: np.ndarray,
    out_w: int = RECT_W,
    out_h: int = RECT_H,
) -> Image.Image:
    """Perspective-rectify a license plate quad into canonical 160x48 horizontal strip."""
    dst = np.array(
        [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
        dtype=np.float64,
    )
    return warp_perspective_pil(scene, np.asarray(corners_px, dtype=np.float64), dst, (out_w, out_h))


def crop_bbox_unrectified(
    scene: Image.Image,
    corners_px: np.ndarray,
    out_w: int = RECT_W,
    out_h: int = RECT_H,
) -> Image.Image:
    """Baseline ablation: axis-aligned bounding box crop WITHOUT perspective rectification."""
    w, h = scene.size
    pts = np.asarray(corners_px, dtype=np.float64)
    x0 = max(0, int(np.floor(pts[:, 0].min())))
    y0 = max(0, int(np.floor(pts[:, 1].min())))
    x1 = min(w, int(np.ceil(pts[:, 0].max())))
    y1 = min(h, int(np.ceil(pts[:, 1].max())))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return scene.resize((out_w, out_h), Image.Resampling.BILINEAR)
    return scene.crop((x0, y0, x1, y1)).resize((out_w, out_h), Image.Resampling.BILINEAR)


def polygon_iou(poly_a: np.ndarray, poly_b: np.ndarray, grid_size: int = 128) -> float:
    """Compute IoU between two convex quads (normalized in [0, 1])."""
    def raster(poly: np.ndarray) -> np.ndarray:
        im = Image.new("L", (grid_size, grid_size), 0)
        pts = [(float(x * grid_size), float(y * grid_size)) for x, y in poly]
        ImageDraw.Draw(im).polygon(pts, fill=1)
        return np.asarray(im, dtype=np.bool_)

    ma = raster(poly_a)
    mb = raster(poly_b)
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return float(inter / union) if union > 0 else 0.0
