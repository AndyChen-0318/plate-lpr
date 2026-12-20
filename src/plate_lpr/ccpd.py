"""Plug-and-play USTC CCPD (Chinese City Parking Dataset) real-world dataset adapter.

CCPD encodes full annotations directly in each JPEG filename:
  <area>-<tilt_x>_<tilt_y>-<bbox>-<vertices>-<plate_indices>-<brightness>-<blurriness>.jpg
Example:
  025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg

This adapter enables zero-code-change fine-tuning or real-world evaluation of PlateNet
whenever CCPD2019 / CCPD2020 (Green New-Energy) images are placed in a local directory.
"""

from dataclasses import dataclass
import os
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .charset import encode_plate_text

# Official CCPD character index lookup tables
CCPD_PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
    "新", "警", "学", "O",
]
CCPD_ALPHABETS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "O",
]
CCPD_ADS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "O",
]


@dataclass
class CCPDAnnotation:
    image_path: str
    plate_text: str
    corners_px: np.ndarray  # (4, 2) ordered as (TL, TR, BR, BL)
    plate_type: str         # "green" if 8 chars else "blue"


def parse_ccpd_filename(path: str) -> Optional[CCPDAnnotation]:
    """Parse a CCPD2019/CCPD2020 filename into ordered (TL, TR, BR, BL) corners & plate text."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("-")
    if len(parts) < 7:
        return None
    try:
        # CCPD vertices are stored in order: (BR, BL, TL, TR)
        raw_verts = [tuple(map(float, pt.split("&"))) for pt in parts[3].split("_")]
        if len(raw_verts) != 4:
            return None
        br, bl, tl, tr = raw_verts
        corners = np.array([tl, tr, br, bl], dtype=np.float32)

        idx_list = [int(v) for v in parts[4].split("_")]
        if len(idx_list) not in (7, 8):
            return None
        prov = CCPD_PROVINCES[idx_list[0]]
        city = CCPD_ALPHABETS[idx_list[1]]
        tail = "".join(CCPD_ADS[i] for i in idx_list[2:])
        text = prov + city + tail
        if "O" in text or "警" in text or "学" in text:
            return None
        ptype = "green" if len(text) == 8 else "blue"
        return CCPDAnnotation(image_path=path, plate_text=text, corners_px=corners, plate_type=ptype)
    except (ValueError, IndexError):
        return None


class CCPDDataset(Dataset):
    """PyTorch Dataset wrapper for real-world CCPD2019 / CCPD2020 image directories."""

    def __init__(self, image_dir: str, det_size: Tuple[int, int] = (256, 192)):
        self.det_size = det_size
        self.samples: List[CCPDAnnotation] = []
        if os.path.isdir(image_dir):
            for fn in sorted(os.listdir(image_dir)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    ann = parse_ccpd_filename(os.path.join(image_dir, fn))
                    if ann is not None:
                        self.samples.append(ann)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        ann = self.samples[index]
        img = Image.open(ann.image_path).convert("RGB")
        w, h = img.size
        small = img.resize(self.det_size, Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0).permute(2, 0, 1)
        norm_corners = ann.corners_px.copy()
        norm_corners[:, 0] /= float(w)
        norm_corners[:, 1] /= float(h)
        return {
            "image": tensor,
            "corners_norm": torch.from_numpy(norm_corners),
            "plate_text": ann.plate_text,
            "target_ids": torch.tensor(encode_plate_text(ann.plate_text), dtype=torch.long),
            "plate_type": ann.plate_type,
        }
