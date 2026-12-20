"""End-to-end PlateNet inference pipeline & dark-lab visual report renderer."""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from .charset import (
    PLATE_TYPES_ZH,
    RECT_H,
    RECT_W,
    ctc_grammar_decode,
    ctc_greedy_decode,
)
from .geometry import crop_bbox_unrectified, rectify_plate
from .synth import load_font


@dataclass
class PlateResult:
    pred_corners_px: np.ndarray        # (4, 2) float32
    rectified_plate: Image.Image       # 160x48 RGB
    raw_text: str                      # CTC greedy decoded text
    grammar_text: str                  # GA 36-2018 syntax-constrained decoded text
    confidence: float
    ctc_probs: np.ndarray              # (40, 67) float32 Softmax probability matrix
    spans: List[Tuple[int, int, float]]
    latency_ms: Dict[str, float] = field(default_factory=dict)


class PlateNetPipeline:
    """Two-stage end-to-end license plate localization + CTC recognition pipeline."""

    def __init__(
        self,
        corner_model: torch.nn.Module,
        rec_model: torch.nn.Module,
        device: Optional[torch.device] = None,
        use_fp16: bool = False,
        det_w: int = 256,
        det_h: int = 192,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.det_w = det_w
        self.det_h = det_h
        self.corner_model = corner_model.to(self.device).eval()
        self.rec_model = rec_model.to(self.device).eval()

    @torch.inference_mode()
    def predict_corners(self, scene: Image.Image) -> np.ndarray:
        w, h = scene.size
        small = scene.resize((self.det_w, self.det_h), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        inp = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_fp16):
            coords_norm, _ = self.corner_model(inp)
        coords = coords_norm[0].float().cpu().numpy()
        coords[:, 0] *= float(w)
        coords[:, 1] *= float(h)
        return coords.astype(np.float32)

    @torch.inference_mode()
    def recognize_strip(self, plate_strip: Image.Image) -> Tuple[str, str, float, np.ndarray, list]:
        if plate_strip.size != (RECT_W, RECT_H):
            plate_strip = plate_strip.resize((RECT_W, RECT_H), Image.Resampling.BILINEAR)
        arr = np.asarray(plate_strip, dtype=np.float32) / 255.0
        inp = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_fp16):
            logits = self.rec_model(inp)  # (40, 1, 67)
        probs = F.softmax(logits.float()[:, 0, :], dim=-1).cpu().numpy()
        raw_txt, conf, spans = ctc_greedy_decode(probs)
        gram_txt, gram_conf = ctc_grammar_decode(probs)
        return raw_txt, gram_txt, gram_conf, probs, spans

    def predict(self, scene: Image.Image, use_rectification: bool = True) -> PlateResult:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        corners = self.predict_corners(scene)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        strip = rectify_plate(scene, corners) if use_rectification else crop_bbox_unrectified(scene, corners)
        t2 = time.perf_counter()

        raw_txt, gram_txt, conf, probs, spans = self.recognize_strip(strip)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()

        return PlateResult(
            pred_corners_px=corners,
            rectified_plate=strip,
            raw_text=raw_txt,
            grammar_text=gram_txt,
            confidence=conf,
            ctc_probs=probs,
            spans=spans,
            latency_ms={
                "corner_det": (t1 - t0) * 1000.0,
                "rectify": (t2 - t1) * 1000.0,
                "ctc_rec": (t3 - t2) * 1000.0,
                "total": (t3 - t0) * 1000.0,
            },
        )


def render_multi_plate_showcase(
    cases: List[Tuple[Image.Image, object, PlateResult]],
) -> Image.Image:
    """Render 3-column dark-lab showcase (Blue 7-char / Green 8-char EV / Yellow 7-char)."""
    n = len(cases)
    col_w = 480
    gap = 20
    pad = 24
    W = pad * 2 + n * col_w + (n - 1) * gap
    H = 656
    canvas = Image.new("RGB", (W, H), (10, 11, 20))
    draw = ImageDraw.Draw(canvas)

    f_h1 = load_font(22, chinese=True)
    f_h2 = load_font(15, chinese=True)
    f_plate = load_font(26, chinese=True)
    f_body = load_font(13, chinese=True)
    f_mono = load_font(12, chinese=False)

    draw.rectangle([0, 0, W, 56], fill=(17, 19, 34))
    draw.line([(0, 56), (W, 56)], fill=(65, 72, 105), width=1)
    draw.text(
        (24, 15),
        "PlateNet 复杂场景多车型车牌端到端实测（蓝牌 7 位 · 新能源绿牌 8 位 · 黄牌 7 位）",
        fill=(242, 244, 252),
        font=f_h1,
    )

    type_colors = {"blue": (56, 189, 248), "green": (52, 211, 153), "yellow": (251, 191, 36)}

    for idx, (scene, gt, res) in enumerate(cases):
        x0 = pad + idx * (col_w + gap)
        y0 = 74
        accent = type_colors.get(gt.plate_type, (167, 139, 250))

        # Outer card
        draw.rounded_rectangle([x0, y0, x0 + col_w, H - 20], radius=12, fill=(16, 18, 32), outline=(48, 55, 84), width=1)
        draw.text((x0 + 16, y0 + 12), f"案例 {idx + 1} · {PLATE_TYPES_ZH[gt.plate_type]}（Hard 困难集）", fill=accent, font=f_h2)

        # Scene image with GT (gray) & Pred (cyan) 4-corner quad
        sc_w, sc_h = col_w - 32, int((col_w - 32) * (320.0 / 512.0))  # 448 x 280
        sc_disp = scene.resize((sc_w, sc_h), Image.Resampling.BILINEAR)
        sdraw = ImageDraw.Draw(sc_disp)
        sx = sc_w / float(scene.size[0])
        sy = sc_h / float(scene.size[1])

        gt_pts = [(float(x * sx), float(y * sy)) for x, y in gt.corners_px]
        sdraw.polygon(gt_pts, outline=(148, 163, 184), width=2)
        pr_pts = [(float(x * sx), float(y * sy)) for x, y in res.pred_corners_px]
        sdraw.polygon(pr_pts, outline=(56, 189, 248), width=3)
        for px, py in pr_pts:
            sdraw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(139, 92, 246), outline=(255, 255, 255), width=2)

        canvas.paste(sc_disp, (x0 + 16, y0 + 42))
        draw.rectangle([x0 + 16, y0 + 42, x0 + 16 + sc_w, y0 + 42 + sc_h], outline=accent, width=1)

        # DLT Rectified Strip
        ry = y0 + 42 + sc_h + 14
        draw.text((x0 + 16, ry), "DLT 单应性透视拉正 (160×48)：", fill=(148, 160, 184), font=f_body)
        strip_big = res.rectified_plate.resize((320, 72), Image.Resampling.BILINEAR)
        canvas.paste(strip_big, (x0 + 16, ry + 24))
        draw.rectangle([x0 + 16, ry + 24, x0 + 336, ry + 96], outline=(139, 92, 246), width=1)

        # Recognition Result Box
        ok = res.grammar_text == gt.plate_text
        by = ry + 108
        draw.rounded_rectangle([x0 + 16, by, x0 + col_w - 16, H - 34], radius=8, fill=(10, 12, 22), outline=(52, 211, 153) if ok else (244, 63, 94), width=1)
        draw.text((x0 + 28, by + 10), f"识别：{res.grammar_text}", fill=(52, 211, 153) if ok else (244, 63, 94), font=f_plate)
        verdict = "√ 整牌完全匹配" if ok else f"× 真值: {gt.plate_text}"
        draw.text((x0 + 28, by + 48), f"{verdict}   |   置信度 {res.confidence * 100:.1f}%", fill=(203, 213, 225), font=f_body)
        draw.text(
            (x0 + 28, by + 72),
            f"耗时: {res.latency_ms['total']:.1f} ms  (角点 {res.latency_ms['corner_det']:.1f} + 拉正 {res.latency_ms['rectify']:.1f} + CTC {res.latency_ms['ctc_rec']:.1f})",
            fill=(125, 211, 252),
            font=f_body,
        )

    return canvas
