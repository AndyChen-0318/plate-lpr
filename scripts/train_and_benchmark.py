"""Train Stage-1 & Stage-2 PlateNet models on RTX 4060 Ti and run full 4-part ablations."""

import io
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from plate_lpr.charset import (
    BLANK_IDX,
    CHARS,
    NUM_CLASSES,
    PROVINCES,
    RECT_H,
    RECT_W,
    ctc_grammar_decode,
    ctc_greedy_decode,
    edit_distance,
    encode_plate_text,
)
from plate_lpr.geometry import crop_bbox_unrectified, polygon_iou, rectify_plate, warp_perspective_pil
from plate_lpr.models import (
    CRNNBiGRU,
    LPRNetLite,
    LPRNetSE,
    PlateCornerDSNT,
    PlateCornerFC,
    count_parameters,
    plate_dsnt_loss,
)
from plate_lpr.pipeline import PlateNetPipeline, render_multi_plate_showcase
from plate_lpr.synth import (
    PlateGroundTruth,
    _apply_motion_blur,
    render_canonical_plate,
    render_plate_scene,
    sample_plate_text,
)

CKPT_DIR = os.path.join(ROOT, "checkpoints")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def set_seed(seed: int = 2026) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# 1. Dataset Synthesis (Strictly Seed-Isolated Train / Val / Test)
# ---------------------------------------------------------------------

def build_corner_dataset(
    n_samples: int,
    seed: int,
    det_w: int = 256,
    det_h: int = 192,
    tier_weights: Tuple[float, float, float] = (0.18, 0.41, 0.41),
) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    tiers = ("clean", "normal", "hard")
    imgs = np.empty((n_samples, 3, det_h, det_w), dtype=np.float32)
    coords = np.empty((n_samples, 4, 2), dtype=np.float32)

    for i in range(n_samples):
        tier = tiers[int(rng.choice(3, p=tier_weights))]
        sc, gt, _ = render_plate_scene(rng, tier=tier, scene_w=384, scene_h=240)
        small = sc.resize((det_w, det_h), Image.Resampling.BILINEAR)
        imgs[i] = (np.asarray(small, dtype=np.float32) / 255.0).transpose(2, 0, 1)
        coords[i, :, 0] = gt.corners_px[:, 0] / 384.0
        coords[i, :, 1] = gt.corners_px[:, 1] / 240.0
    return torch.from_numpy(imgs), torch.from_numpy(coords)


def build_ctc_strip_dataset(
    n_samples: int,
    seed: int,
    tier_weights: Tuple[float, float, float] = (0.15, 0.40, 0.45),
) -> Tuple[torch.Tensor, List[List[int]], List[str]]:
    """Fast balanced 48x160 strip generator matching Stage-1 DLT rectified distribution."""
    rng = np.random.default_rng(seed)
    tiers = ("clean", "normal", "hard")
    ptypes = ("blue", "green", "yellow")
    imgs = np.empty((n_samples, 3, RECT_H, RECT_W), dtype=np.float32)
    targets: List[List[int]] = []
    texts: List[str] = []

    yy, xx = np.mgrid[0:RECT_H, 0:RECT_W].astype(np.float32)
    xn = xx / float(RECT_W)
    yn = yy / float(RECT_H)

    for i in range(n_samples):
        tier = tiers[int(rng.choice(3, p=tier_weights))]
        ptype = ptypes[int(rng.choice(3, p=[0.48, 0.34, 0.18]))]
        # Stratified province rotation so all 31 Chinese provinces receive balanced supervision!
        raw_txt = sample_plate_text(rng, ptype)
        prov = PROVINCES[i % len(PROVINCES)]
        txt = prov + raw_txt[1:]

        canon = render_canonical_plate(txt, ptype, rng)
        pw, ph = canon.size

        # Embed inside slight padded car-body border & apply jittered DLT warp to simulate Stage-1 drift
        pad = 24
        bg_val = tuple(int(v) for v in rng.integers(25, 195, size=3))
        padded = Image.new("RGB", (pw + 2 * pad, ph + 2 * pad), bg_val)
        padded.paste(canon, (pad, pad))

        jit = 1.2 if tier == "clean" else (5.5 if tier == "normal" else 9.5)
        src_pts = np.array(
            [
                [pad + rng.uniform(-jit, jit), pad + rng.uniform(-jit, jit)],
                [pad + pw - 1 + rng.uniform(-jit, jit), pad + rng.uniform(-jit, jit)],
                [pad + pw - 1 + rng.uniform(-jit, jit), pad + ph - 1 + rng.uniform(-jit, jit)],
                [pad + rng.uniform(-jit, jit), pad + ph - 1 + rng.uniform(-jit, jit)],
            ],
            dtype=np.float64,
        )
        dst_pts = np.array([[0, 0], [RECT_W - 1, 0], [RECT_W - 1, RECT_H - 1], [0, RECT_H - 1]], dtype=np.float64)
        strip = warp_perspective_pil(padded, src_pts, dst_pts, (RECT_W, RECT_H))
        arr = np.asarray(strip, dtype=np.float32)

        if tier != "clean":
            exp = rng.uniform(0.45, 1.15) if tier == "hard" else rng.uniform(0.72, 1.12)
            gx = rng.uniform(-0.30, 0.30) if tier == "hard" else rng.uniform(-0.15, 0.15)
            gy = rng.uniform(-0.25, 0.25) if tier == "hard" else rng.uniform(-0.12, 0.12)
            arr = arr * np.clip(exp * (1.0 + gx * (xn - 0.5) + gy * (yn - 0.5)), 0.32, 1.25)[..., None]

            if rng.random() < (0.72 if tier == "hard" else 0.30):
                ang = rng.uniform(0, 2 * math.pi)
                proj = (xn - 0.5) * math.cos(ang) + (yn - 0.5) * math.sin(ang)
                edge = rng.uniform(-0.25, 0.25)
                band = 1.0 / (1.0 + np.exp(-(proj - edge) / rng.uniform(0.03, 0.08)))
                dark = rng.uniform(0.28, 0.48) if tier == "hard" else rng.uniform(0.14, 0.26)
                arr = arr * (1.0 - dark * band[..., None])

            if rng.random() < (0.45 if tier == "hard" else 0.12):
                lx, ly = rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
                glare = np.exp(-0.5 * (((xn - lx) / 0.18) ** 2 + ((yn - ly) / 0.30) ** 2))
                arr = arr + glare[..., None] * rng.uniform(40.0, 90.0)

            if rng.random() < (0.50 if tier == "hard" else 0.18):
                arr = _apply_motion_blur(arr, length=int(rng.choice([3, 5]) if tier == "hard" else 3))

            arr = arr * rng.uniform(0.90, 1.10, size=(1, 1, 3)) + rng.normal(0.0, 7.5 if tier == "hard" else 3.5, size=arr.shape)
            im_tmp = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
            if rng.random() < (0.45 if tier == "hard" else 0.20):
                im_tmp = im_tmp.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 1.0 if tier == "hard" else 0.6)))
            buf = io.BytesIO()
            im_tmp.save(buf, format="JPEG", quality=int(rng.integers(52, 82) if tier == "hard" else rng.integers(72, 92)))
            buf.seek(0)
            arr = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)

        imgs[i] = (np.clip(arr, 0, 255) / 255.0).transpose(2, 0, 1)
        targets.append(encode_plate_text(txt))
        texts.append(txt)

    return torch.from_numpy(imgs), targets, texts


def build_stratified_test_scenes(
    per_tier: int = 200,
    seed: int = 9999,
) -> List[Tuple[Image.Image, PlateGroundTruth]]:
    """600 strictly unseen 512x320 road/vehicle test scenes (200 Clean / 200 Normal / 200 Hard)."""
    rng = np.random.default_rng(seed)
    samples: List[Tuple[Image.Image, PlateGroundTruth]] = []
    ptypes = ("blue", "green", "yellow")
    for tier in ("clean", "normal", "hard"):
        for idx in range(per_tier):
            # Ensure rich coverage across all 3 plate types: ~45% blue, ~35% green 8-char, ~20% yellow
            ptype = ptypes[0] if idx < int(per_tier * 0.45) else (ptypes[1] if idx < int(per_tier * 0.80) else ptypes[2])
            sc, gt, _ = render_plate_scene(rng, tier=tier, plate_type=ptype, scene_w=512, scene_h=320)
            samples.append((sc, gt))
    return samples


# ---------------------------------------------------------------------
# 2. GPU Training Loops
# ---------------------------------------------------------------------

def train_corner_model(
    model: nn.Module,
    name: str,
    use_dsnt: bool,
    tr_x: torch.Tensor,
    tr_y: torch.Tensor,
    va_x: torch.Tensor,
    va_y: torch.Tensor,
    device: torch.device,
    epochs: int = 34,
    batch_size: int = 64,
    lr: float = 2.2e-3,
) -> Dict[str, object]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    dl_tr = DataLoader(TensorDataset(tr_x, tr_y), batch_size=batch_size, shuffle=True)
    dl_va = DataLoader(TensorDataset(va_x, va_y), batch_size=batch_size, shuffle=False)

    scale_px = torch.tensor([512.0, 320.0], device=device).view(1, 1, 2)
    history = {"train_loss": [], "val_err_px": []}
    best_err = 1e9
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for bx, by in dl_tr:
            bx, by = bx.to(device), by.to(device)
            if torch.rand(1).item() < 0.6:
                sc = 0.84 + 0.32 * torch.rand((bx.size(0), 1, 1, 1), device=device)
                bi = -0.06 + 0.12 * torch.rand((bx.size(0), 1, 1, 1), device=device)
                bx = torch.clamp(bx * sc + bi, 0.0, 1.0)
            opt.zero_grad(set_to_none=True)
            pc, phm = model(bx)
            loss = plate_dsnt_loss(pc, phm, by) if use_dsnt else F.smooth_l1_loss(pc, by, beta=0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item()) * bx.size(0)
            n_tr += bx.size(0)
        sched.step()

        model.eval()
        errs = []
        with torch.inference_mode():
            for bx, by in dl_va:
                bx, by = bx.to(device), by.to(device)
                pc, _ = model(bx)
                dist = torch.linalg.norm((pc - by) * scale_px, dim=-1)
                errs.append(dist.cpu().numpy())
        mean_err = float(np.concatenate(errs, axis=0).mean())
        history["train_loss"].append(round(tr_loss / n_tr, 6))
        history["val_err_px"].append(round(mean_err, 3))
        if mean_err < best_err:
            best_err = mean_err
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, epochs):
            print(f"[{name}] Epoch {ep:02d}/{epochs} | loss={tr_loss / n_tr:.5f} | val_err@512x320={mean_err:.2f} px")

    model.load_state_dict(best_state)
    return {
        "name": name,
        "params": count_parameters(model),
        "best_val_err_px": round(best_err, 3),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def train_ctc_model(
    model: nn.Module,
    name: str,
    tr_x: torch.Tensor,
    tr_targets: List[List[int]],
    va_x: torch.Tensor,
    va_texts: List[str],
    device: torch.device,
    epochs: int = 34,
    batch_size: int = 128,
    lr: float = 2.4e-3,
) -> Dict[str, object]:
    model = model.to(device)
    ctc = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-5)

    n_tr = len(tr_targets)
    history = {"train_loss": [], "val_plate_acc": [], "val_char_acc": []}
    best_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n_tr)
        ep_loss = 0.0
        for start in range(0, n_tr, batch_size):
            idxs = perm[start : start + batch_size]
            bx = tr_x[idxs].to(device)
            # Fast GPU photometric + micro-noise augmentation
            gain = 0.84 + 0.32 * torch.rand((bx.size(0), 1, 1, 1), device=device)
            bias = -0.07 + 0.14 * torch.rand((bx.size(0), 1, 1, 1), device=device)
            bx = torch.clamp(bx * gain + bias + torch.randn_like(bx) * 0.02, 0.0, 1.0)

            flat_t = []
            t_lens = []
            for ii in idxs:
                seq = tr_targets[int(ii)]
                flat_t.extend(seq)
                t_lens.append(len(seq))
            targets_t = torch.tensor(flat_t, dtype=torch.long, device=device)
            target_lens_t = torch.tensor(t_lens, dtype=torch.long, device=device)
            input_lens_t = torch.full((bx.size(0),), 40, dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            logits = model(bx)  # (40, B, 67)
            log_probs = F.log_softmax(logits, dim=-1)
            loss = ctc(log_probs, targets_t, input_lens_t, target_lens_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
            ep_loss += float(loss.item()) * bx.size(0)
        sched.step()

        # Validation plate accuracy & char accuracy
        model.eval()
        plate_ok, tot_chars, tot_ed = 0, 0, 0
        with torch.inference_mode():
            for start in range(0, len(va_texts), 256):
                bx = va_x[start : start + 256].to(device)
                probs = F.softmax(model(bx), dim=-1).cpu().numpy()  # (40, B, 67)
                for j in range(probs.shape[1]):
                    gt_s = va_texts[start + j]
                    pr_s, _, _ = ctc_greedy_decode(probs[:, j, :])
                    if pr_s == gt_s:
                        plate_ok += 1
                    tot_chars += len(gt_s)
                    tot_ed += edit_distance(pr_s, gt_s)
        p_acc = plate_ok / float(len(va_texts))
        c_acc = max(0.0, 1.0 - tot_ed / float(max(tot_chars, 1)))
        history["train_loss"].append(round(ep_loss / n_tr, 5))
        history["val_plate_acc"].append(round(p_acc, 5))
        history["val_char_acc"].append(round(c_acc, 5))
        if p_acc > best_acc:
            best_acc = p_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, epochs):
            print(f"[{name}] Epoch {ep:02d}/{epochs} | ctc_loss={ep_loss / n_tr:.4f} | val_plate_acc={p_acc * 100:.2f}% | char_acc={c_acc * 100:.2f}%")

    model.load_state_dict(best_state)
    return {
        "name": name,
        "params": count_parameters(model),
        "best_val_plate_acc": round(best_acc, 5),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }


# ---------------------------------------------------------------------
# 3. Full End-to-End Evaluation & 4 Ablations on Unseen 600-Scene Test Set
# ---------------------------------------------------------------------

def eval_corner_model(
    model: nn.Module,
    test_scenes: List[Tuple[Image.Image, PlateGroundTruth]],
    device: torch.device,
) -> Dict[str, object]:
    model = model.to(device).eval()
    by_tier_err = {"clean": [], "normal": [], "hard": []}
    by_tier_iou = {"clean": [], "normal": [], "hard": []}

    with torch.inference_mode():
        for sc, gt in test_scenes:
            w, h = sc.size
            small = sc.resize((256, 192), Image.Resampling.BILINEAR)
            inp = torch.from_numpy((np.asarray(small, dtype=np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
            pc, _ = model(inp)
            p_norm = pc[0].cpu().numpy()
            g_norm = gt.corners_px / np.array([w, h], dtype=np.float32)
            p_px = p_norm * np.array([w, h], dtype=np.float32)
            by_tier_err[gt.tier].append(float(np.linalg.norm(p_px - gt.corners_px, axis=1).mean()))
            by_tier_iou[gt.tier].append(polygon_iou(p_norm, g_norm))

    all_e = by_tier_err["clean"] + by_tier_err["normal"] + by_tier_err["hard"]
    all_i = by_tier_iou["clean"] + by_tier_iou["normal"] + by_tier_iou["hard"]
    return {
        "overall_mean_err_px": round(float(np.mean(all_e)), 3),
        "overall_median_err_px": round(float(np.median(all_e)), 3),
        "overall_iou": round(float(np.mean(all_i)), 4),
        "success_iou_85": round(float(np.mean([i >= 0.85 for i in all_i])), 4),
        "by_tier_mean_err_px": {t: round(float(np.mean(v)), 3) for t, v in by_tier_err.items()},
        "by_tier_iou": {t: round(float(np.mean(v)), 4) for t, v in by_tier_iou.items()},
    }


def eval_e2e_scheme(
    scheme_name: str,
    test_scenes: List[Tuple[Image.Image, PlateGroundTruth]],
    corner_model: nn.Module,
    rec_model: nn.Module,
    use_rectification: bool,
    use_grammar: bool,
    device: torch.device,
) -> Dict[str, object]:
    pipe = PlateNetPipeline(corner_model, rec_model, device=device)

    def blank_bucket():
        return {"n": 0, "plate_ok": 0, "prov_ok": 0, "tot_chars": 0, "tot_ed": 0}

    by_tier = {t: blank_bucket() for t in ("clean", "normal", "hard")}
    by_type = {p: blank_bucket() for p in ("blue", "green", "yellow")}
    pos_hits = [0] * 8
    pos_tots = [0] * 8

    for sc, gt in test_scenes:
        res = pipe.predict(sc, use_rectification=use_rectification)
        pred = res.grammar_text if use_grammar else res.raw_text
        exact = int(pred == gt.plate_text)
        prov_ok = int(len(pred) > 0 and pred[0] == gt.plate_text[0])
        ed = edit_distance(pred, gt.plate_text)

        for bucket in (by_tier[gt.tier], by_type[gt.plate_type]):
            bucket["n"] += 1
            bucket["plate_ok"] += exact
            bucket["prov_ok"] += prov_ok
            bucket["tot_chars"] += len(gt.plate_text)
            bucket["tot_ed"] += ed

        for pos, ch in enumerate(gt.plate_text):
            pos_tots[pos] += 1
            if pos < len(pred) and pred[pos] == ch:
                pos_hits[pos] += 1

    def finalize(b):
        return {
            "n": b["n"],
            "plate_acc": round(b["plate_ok"] / max(b["n"], 1), 5),
            "char_acc": round(max(0.0, 1.0 - b["tot_ed"] / max(b["tot_chars"], 1)), 5),
            "province_acc": round(b["prov_ok"] / max(b["n"], 1), 5),
        }

    overall_b = {
        k: sum(by_tier[t][k] for t in ("clean", "normal", "hard"))
        for k in ("n", "plate_ok", "prov_ok", "tot_chars", "tot_ed")
    }
    return {
        "scheme": scheme_name,
        "overall": finalize(overall_b),
        "by_tier": {t: finalize(by_tier[t]) for t in ("clean", "normal", "hard")},
        "by_type": {p: finalize(by_type[p]) for p in ("blue", "green", "yellow")},
        "pos_acc": [round(h / max(t, 1), 5) for h, t in zip(pos_hits, pos_tots)],
    }


def benchmark_latency(
    corner_model: nn.Module,
    crnn_model: nn.Module,
    lprse_model: nn.Module,
    sample_scenes: List[Image.Image],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    out = {}
    configs = [
        ("cpu_crnn", crnn_model, torch.device("cpu"), False),
        ("cpu_lprse", lprse_model, torch.device("cpu"), False),
    ]
    if device.type == "cuda":
        configs.extend([
            ("gpu_fp32_crnn", crnn_model, device, False),
            ("gpu_fp32_lprse", lprse_model, device, False),
            ("gpu_fp16_lprse", lprse_model, device, True),
        ])
    for name, rm, dev, fp16 in configs:
        pipe = PlateNetPipeline(corner_model, rm, device=dev, use_fp16=fp16)
        for s in sample_scenes[:8]:
            pipe.predict(s, use_rectification=True)
        keys = ("corner_det", "rectify", "ctc_rec", "total")
        acc = {k: [] for k in keys}
        for s in sample_scenes[:60]:
            r = pipe.predict(s, use_rectification=True)
            for k in keys:
                acc[k].append(r.latency_ms[k])
        avg = {k: round(float(np.mean(acc[k])), 3) for k in keys}
        avg["fps"] = round(1000.0 / max(avg["total"], 1e-6), 1)
        out[name] = avg
    return out


def main() -> None:
    set_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== PlateNet GPU Training & 4-Part Ablation Suite | Device: {gpu_name} ===")

    # 1. Synthesize Datasets
    t0 = time.perf_counter()
    print("Synthesizing Stage-1 CornerNet datasets (2,400 train + 300 val)...")
    c_tr_x, c_tr_y = build_corner_dataset(2400, seed=101)
    c_va_x, c_va_y = build_corner_dataset(300, seed=202, tier_weights=(1/3, 1/3, 1/3))

    print("Synthesizing Stage-2 CTC datasets (10,000 train strips + 1,000 val strips, all 31 provinces balanced)...")
    r_tr_x, r_tr_t, _ = build_ctc_strip_dataset(10000, seed=303)
    r_va_x, _, r_va_txt = build_ctc_strip_dataset(1000, seed=404, tier_weights=(0.2, 0.4, 0.4))

    print("Synthesizing strictly unseen Stratified Test Set (600 x 512x320 road scenes: 200 Clean/Normal/Hard)...")
    test_scenes = build_stratified_test_scenes(per_tier=200, seed=9999)
    print(f"Dataset synthesis complete in {time.perf_counter() - t0:.1f}s!")

    # 2. Train Stage-1 Models
    corner_fc = PlateCornerFC()
    stat_cfc = train_corner_model(corner_fc, "PlateCorner-FC", False, c_tr_x, c_tr_y, c_va_x, c_va_y, device, epochs=34)
    torch.save(corner_fc.state_dict(), os.path.join(CKPT_DIR, "plate_corner_fc.pt"))

    corner_dsnt = PlateCornerDSNT()
    stat_cdsnt = train_corner_model(corner_dsnt, "PlateCorner-DSNT", True, c_tr_x, c_tr_y, c_va_x, c_va_y, device, epochs=34)
    torch.save(corner_dsnt.state_dict(), os.path.join(CKPT_DIR, "plate_corner_dsnt.pt"))

    # 3. Train Stage-2 CTC Recognizers
    crnn = CRNNBiGRU()
    stat_crnn = train_ctc_model(crnn, "CRNN-BiGRU", r_tr_x, r_tr_t, r_va_x, r_va_txt, device, epochs=34)
    torch.save(crnn.state_dict(), os.path.join(CKPT_DIR, "plate_crnn_bigru.pt"))

    lpr_lite = LPRNetLite()
    stat_lite = train_ctc_model(lpr_lite, "LPRNet-Lite", r_tr_x, r_tr_t, r_va_x, r_va_txt, device, epochs=34)
    torch.save(lpr_lite.state_dict(), os.path.join(CKPT_DIR, "plate_lprnet_lite.pt"))

    lpr_se = LPRNetSE()
    stat_se = train_ctc_model(lpr_se, "LPRNet-SE", r_tr_x, r_tr_t, r_va_x, r_va_txt, device, epochs=34)
    torch.save(lpr_se.state_dict(), os.path.join(CKPT_DIR, "plate_lprnet_se.pt"))

    # 4. Run 4-Part Quantitative Ablations on Unseen 600-Scene Test Set
    print("\nRunning Ablation 1: Stage-1 Plate 4-Corner Localization...")
    eval_cfc = eval_corner_model(corner_fc, test_scenes, device)
    eval_cdsnt = eval_corner_model(corner_dsnt, test_scenes, device)

    print("Running Ablation 2 & 3: End-to-End 5-Way Recognition across Clean / Normal / Hard & Blue/Green/Yellow...")
    e2e_unrect = eval_e2e_scheme("BBox Crop (无透视拉正) + CRNN", test_scenes, corner_dsnt, crnn, False, False, device)
    e2e_crnn = eval_e2e_scheme("DLT 拉正 + CRNN-BiGRU", test_scenes, corner_dsnt, crnn, True, False, device)
    e2e_lite = eval_e2e_scheme("DLT 拉正 + LPRNet-Lite", test_scenes, corner_dsnt, lpr_lite, True, False, device)
    e2e_se_raw = eval_e2e_scheme("DLT 拉正 + LPRNet-SE (Raw CTC)", test_scenes, corner_dsnt, lpr_se, True, False, device)
    e2e_se_gram = eval_e2e_scheme("PlateNet (LPRNet-SE + 语法解码)", test_scenes, corner_dsnt, lpr_se, True, True, device)

    print("Running Ablation 4: Hardware Latency & FPS Benchmark...")
    lat_bench = benchmark_latency(corner_dsnt, crnn, lpr_se, [s[0] for s in test_scenes], device)

    ckpt_sizes_kb = {
        fn: round(os.path.getsize(os.path.join(CKPT_DIR, fn)) / 1024.0, 1)
        for fn in ("plate_corner_fc.pt", "plate_corner_dsnt.pt", "plate_crnn_bigru.pt", "plate_lprnet_lite.pt", "plate_lprnet_se.pt")
    }

    # 5. Export Fig 1 (3-Type Hard-Stress Showcase) & CTC Heatmap Payload for Fig 2!
    print("Rendering Fig 1 (3-Type Hard-Stress Showcase) & saving CTC Alignment Data for Fig 2...")
    pipe_vis = PlateNetPipeline(corner_dsnt, lpr_se, device=device)
    # Warm-up steady-state CUDA timing
    for s, _ in test_scenes[:6]:
        pipe_vis.predict(s, use_rectification=True)

    # Pick 1 compelling correctly-recognized Hard case for each of blue / green / yellow (prefer Hubei/Guangdong/Sichuan!)
    chosen_cases = []
    for ptype in ("blue", "green", "yellow"):
        pick = None
        for sc, gt in test_scenes:
            if gt.tier == "hard" and gt.plate_type == ptype:
                r = pipe_vis.predict(sc, use_rectification=True)
                if r.grammar_text == gt.plate_text:
                    pick = (sc, gt, r)
                    if ptype == "blue" and gt.plate_text.startswith("鄂"):
                        break
                    if ptype != "blue":
                        break
        if pick is None:
            for sc, gt in test_scenes:
                if gt.tier == "hard" and gt.plate_type == ptype:
                    pick = (sc, gt, pipe_vis.predict(sc, use_rectification=True))
                    break
        chosen_cases.append(pick)

    fig1 = render_multi_plate_showcase(chosen_cases)
    fig1.save(os.path.join(OUT_DIR, "fig1_lpr_pipeline_showcase.png"))

    # Save exact 8-char Green EV rectified strip & CTC (40, 67) probability matrix for Fig 2!
    ev_sc, ev_gt, ev_res = chosen_cases[1]
    ev_res.rectified_plate.save(os.path.join(OUT_DIR, "ctc_demo_ev_strip.png"))
    ctc_demo_payload = {
        "gt_text": ev_gt.plate_text,
        "pred_text": ev_res.grammar_text,
        "confidence": round(ev_res.confidence, 4),
        "probs": ev_res.ctc_probs.tolist(),
        "spans": [[int(t), int(c), round(float(p), 4)] for t, c, p in ev_res.spans],
    }
    with open(os.path.join(OUT_DIR, "ctc_demo_payload.json"), "w", encoding="utf-8") as f:
        json.dump(ctc_demo_payload, f, ensure_ascii=False)

    # 6. Persist Complete Metrics JSON
    report = {
        "hardware": {"gpu_name": gpu_name, "torch_version": torch.__version__},
        "dataset": {
            "corner_train": 2400,
            "corner_val": 300,
            "ctc_train_strips": 10000,
            "ctc_val_strips": 1000,
            "test_scenes": len(test_scenes),
            "test_per_tier": 200,
        },
        "training": {
            "corner_fc": stat_cfc,
            "corner_dsnt": stat_cdsnt,
            "crnn": stat_crnn,
            "lpr_lite": stat_lite,
            "lpr_se": stat_se,
        },
        "checkpoint_sizes_kb": ckpt_sizes_kb,
        "ablation1_corners": {"corner_fc": eval_cfc, "corner_dsnt": eval_cdsnt},
        "ablation2_e2e": {
            "unrect_crnn": e2e_unrect,
            "dlt_crnn": e2e_crnn,
            "dlt_lpr_lite": e2e_lite,
            "dlt_lpr_se_raw": e2e_se_raw,
            "platenet_full": e2e_se_gram,
        },
        "ablation4_latency": lat_bench,
    }
    metrics_path = os.path.join(OUT_DIR, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ PLATENET FINAL BENCHMARK SUMMARY ================")
    print(f"PlateCorner-FC   | Mean Err: {eval_cfc['overall_mean_err_px']:.2f} px | IoU: {eval_cfc['overall_iou']:.4f} | IoU>=0.85: {eval_cfc['success_iou_85']*100:.1f}% | Params: {stat_cfc['params']:,}")
    print(f"PlateCorner-DSNT | Mean Err: {eval_cdsnt['overall_mean_err_px']:.2f} px | IoU: {eval_cdsnt['overall_iou']:.4f} | IoU>=0.85: {eval_cdsnt['success_iou_85']*100:.1f}% | Params: {stat_cdsnt['params']:,}")
    print("-" * 88)
    for k_name, obj in report["ablation2_e2e"].items():
        ov, hd = obj["overall"], obj["by_tier"]["hard"]
        bt = obj["by_type"]
        print(
            f"{obj['scheme']:<34} | All: {ov['plate_acc']*100:5.2f}% | Hard: {hd['plate_acc']*100:5.2f}% | "
            f"Blue: {bt['blue']['plate_acc']*100:5.1f}% | Green8: {bt['green']['plate_acc']*100:5.1f}% | "
            f"Yellow: {bt['yellow']['plate_acc']*100:5.1f}% | Prov: {ov['province_acc']*100:5.2f}%"
        )
    print("-" * 88)
    for hw, lv in lat_bench.items():
        print(f"Latency [{hw:14s}]: total={lv['total']:6.2f} ms ({lv['fps']:5.1f} FPS) | det={lv['corner_det']:.2f} | rect={lv['rectify']:.2f} | ctc={lv['ctc_rec']:.2f}")
    print(f"Saved full metrics to {metrics_path}")


if __name__ == "__main__":
    main()
