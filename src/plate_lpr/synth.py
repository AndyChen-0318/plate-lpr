"""Physics-inspired multi-type Chinese license plate & complex road capture generator."""

from dataclasses import dataclass
from functools import lru_cache
import io
import math
import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .charset import DIGITS, LETTERS, PROVINCES, RECT_H, RECT_W
from .geometry import warp_perspective_pil

FONT_ZH_CANDIDATES = [
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyhbd.ttc",
]
FONT_EN_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\consolab.ttf",
]


@lru_cache(maxsize=32)
def load_font(size: int, chinese: bool = False) -> ImageFont.FreeTypeFont:
    cands = FONT_ZH_CANDIDATES if chinese else FONT_EN_CANDIDATES
    for path in cands:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


@dataclass
class PlateGroundTruth:
    plate_text: str             # 7-char (blue/yellow) or 8-char (green)
    plate_type: str             # "blue" | "green" | "yellow"
    tier: str                   # "clean" | "normal" | "hard"
    corners_px: np.ndarray      # (4, 2) float32 (TL, TR, BR, BL) in scene coords
    scene_w: int
    scene_h: int


def sample_plate_text(rng: np.random.Generator, plate_type: str) -> str:
    """Sample a valid GA 36-2018 Chinese license plate string."""
    prov = PROVINCES[int(rng.integers(0, len(PROVINCES)))]
    city = LETTERS[int(rng.integers(0, len(LETTERS)))]
    alnum = LETTERS + DIGITS

    if plate_type == "green":
        # New-Energy EV 8-char plate: D (pure EV) or F (PHEV) at index 2
        ev_tag = "D" if rng.random() < 0.72 else "F"
        # Remaining 5 positions: usually 0-1 letter + digits (per GA 36-2018)
        chars = [ev_tag]
        for pos in range(5):
            if pos == 0 and rng.random() < 0.35:
                chars.append(LETTERS[int(rng.integers(0, len(LETTERS)))])
            else:
                chars.append(DIGITS[int(rng.integers(0, len(DIGITS)))])
        return prov + city + "".join(chars)
    else:
        # Blue / Yellow 7-char plate: 5 alphanumeric characters (mostly digits + 1-2 letters)
        chars = []
        n_letters = int(rng.choice([0, 1, 2], p=[0.20, 0.50, 0.30]))
        letter_positions = set(rng.choice(5, size=n_letters, replace=False).tolist()) if n_letters > 0 else set()
        for pos in range(5):
            if pos in letter_positions:
                chars.append(LETTERS[int(rng.integers(0, len(LETTERS)))])
            else:
                chars.append(DIGITS[int(rng.integers(0, len(DIGITS)))])
        return prov + city + "".join(chars)


def render_canonical_plate(
    text: str,
    plate_type: str,
    rng: np.random.Generator,
) -> Image.Image:
    """Render high-resolution canonical GA 36-2018 Chinese license plate (440/480 x 140)."""
    is_green = plate_type == "green"
    W = 480 if is_green else 440
    H = 140

    if plate_type == "blue":
        base_r = rng.uniform(14, 34)
        base_g = rng.uniform(56, 92)
        base_b = rng.uniform(148, 202)
        arr = np.zeros((H, W, 3), dtype=np.float32)
        arr[..., 0] = base_r
        arr[..., 1] = base_g
        arr[..., 2] = base_b
        # Subtle metallic sheen
        yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None, None]
        arr += (1.0 - yy * yy) * rng.uniform(6.0, 16.0)
        fg_color = (242, 245, 250)
        border_color = (232, 238, 248)
    elif plate_type == "green":
        # Authentic white-to-emerald-green vertical gradient
        arr = np.zeros((H, W, 3), dtype=np.float32)
        t = np.linspace(0.0, 1.0, H, dtype=np.float32)
        # Top ~22% crisp white-mint, smoothly transitioning to vivid EV green
        g_blend = np.clip((t - 0.16) / 0.72, 0.0, 1.0)[:, None]
        top_c = np.array([238.0, 245.0, 240.0], dtype=np.float32)
        bot_c = np.array([rng.uniform(42, 76), rng.uniform(182, 214), rng.uniform(76, 110)], dtype=np.float32)
        grad = top_c[None, :] * (1.0 - g_blend) + bot_c[None, :] * g_blend
        arr[:] = grad[:, None, :]
        fg_color = (18, 20, 24)
        border_color = (22, 26, 30)
    else:  # yellow
        arr = np.zeros((H, W, 3), dtype=np.float32)
        arr[..., 0] = rng.uniform(222, 248)
        arr[..., 1] = rng.uniform(174, 206)
        arr[..., 2] = rng.uniform(18, 46)
        fg_color = (18, 20, 22)
        border_color = (22, 24, 28)

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Rounded outer plate border & mounting rivets
    draw.rounded_rectangle([6, 6, W - 7, H - 7], radius=12, outline=border_color, width=4)
    rivet_col = (195, 202, 214) if plate_type == "blue" else (72, 78, 86)
    for rx, ry in [(108, 17), (W - 108, 17), (108, H - 18), (W - 108, H - 18)]:
        draw.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], fill=rivet_col)

    # Character layout with clean inner margin inside rounded border
    if is_green:
        # 8 characters in 480px width: [Prov][City] [dot] [6 chars]
        f_zh = load_font(66, chinese=True)
        f_en = load_font(76, chinese=False)
        centers_x = [52, 108, 178, 229, 280, 331, 382, 433]
        # EV circular separator emblem between slot 1 and 2
        draw.ellipse([136, 62, 152, 78], fill=(38, 158, 72), outline=fg_color, width=2)
    else:
        # 7 characters in 440px width: [Prov][City] [dot] [5 chars]
        f_zh = load_font(70, chinese=True)
        f_en = load_font(80, chinese=False)
        centers_x = [54, 112, 184, 237, 290, 343, 396]
        draw.ellipse([142, 64, 154, 76], fill=fg_color)

    for idx, ch in enumerate(text):
        font = f_zh if idx == 0 else f_en
        cx = centers_x[idx] + rng.uniform(-1.5, 1.5)
        cy = H * 0.50 + rng.uniform(-1.5, 1.5)
        bbox = draw.textbbox((0, 0), ch, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = cx - tw / 2.0 - bbox[0]
        ty = cy - th / 2.0 - bbox[1]
        # Subtle embossed drop-shadow for metallic plate realism
        if plate_type == "blue":
            draw.text((tx + 1.5, ty + 1.5), ch, fill=(10, 28, 80), font=font)
        draw.text((tx, ty), ch, fill=fg_color, font=font)

    return img


def _generate_vehicle_scene_bg(rng: np.random.Generator, w: int, h: int, tier: str) -> np.ndarray:
    """Procedurally generate realistic car rear/front bumper, grille & road background."""
    # Metallic car body paint tones (charcoal, silver, pearl white, navy, dark red, olive)
    palettes = [
        (42, 46, 54), (178, 184, 192), (222, 224, 228),
        (34, 48, 76), (118, 34, 38), (62, 68, 64),
    ]
    base = np.array(palettes[int(rng.integers(0, len(palettes)))], dtype=np.float32)
    if tier == "hard" and rng.random() < 0.45:
        base *= rng.uniform(0.38, 0.68)  # nighttime vehicle body

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Curved bumper shading
    curve = 1.0 + 0.16 * np.sin((yy / h) * math.pi) - 0.12 * np.abs(xx / w - 0.5)
    bg = np.clip(base[None, None, :] * curve[..., None], 0, 255)

    img = Image.fromarray(bg.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Lower asphalt road band
    road_y = int(h * rng.uniform(0.76, 0.90))
    road_c = int(rng.uniform(35, 78))
    draw.rectangle([0, road_y, w, h], fill=(road_c, road_c + 2, road_c + 5))

    # Horizontal bumper trim / radiator grille slats
    grille_y0 = int(h * rng.uniform(0.10, 0.24))
    grille_y1 = grille_y0 + int(h * rng.uniform(0.10, 0.18))
    draw.rectangle([int(w * 0.12), grille_y0, int(w * 0.88), grille_y1], fill=(22, 24, 28))
    for sy in range(grille_y0 + 4, grille_y1, 7):
        draw.line([(int(w * 0.14), sy), (int(w * 0.86), sy)], fill=(58, 62, 70), width=2)

    # Left & right subtle taillight / headlight blocks
    is_rear = rng.random() < 0.65
    lamp_c = (175, 36, 38) if is_rear else (218, 224, 232)
    ly0 = int(h * rng.uniform(0.14, 0.30))
    ly1 = ly0 + int(h * rng.uniform(0.12, 0.18))
    draw.rounded_rectangle([8, ly0, int(w * 0.16), ly1], radius=8, fill=lamp_c)
    draw.rounded_rectangle([int(w * 0.84), ly0, w - 8, ly1], radius=8, fill=lamp_c)

    # Recessed bumper frame line
    draw.line([(0, road_y - 12), (w, road_y - 12)], fill=(25, 28, 34), width=3)

    arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, 5.0, size=(h, w, 3))
    return np.clip(arr, 0.0, 255.0)


def _sample_plate_quad(
    rng: np.random.Generator,
    scene_w: int,
    scene_h: int,
    plate_w: int,
    plate_h: int,
    tier: str,
) -> np.ndarray:
    """Sample realistic 3D projective license plate quad (TL, TR, BR, BL)."""
    aspect = plate_w / float(plate_h)
    if tier == "clean":
        w_frac = rng.uniform(0.46, 0.62)
        rot_deg = rng.uniform(-3.5, 3.5)
        yaw_skew = rng.uniform(-0.02, 0.02)
        pitch_skew = rng.uniform(-0.02, 0.02)
        shift_x, shift_y = 0.05, 0.06
    elif tier == "normal":
        w_frac = rng.uniform(0.36, 0.62)
        rot_deg = rng.uniform(-13.0, 13.0)
        yaw_skew = rng.uniform(-0.075, 0.075)
        pitch_skew = rng.uniform(-0.06, 0.06)
        shift_x, shift_y = 0.13, 0.14
    else:  # hard: heavy perspective tilt, off-center & smaller distant plates
        w_frac = rng.uniform(0.30, 0.58)
        rot_deg = rng.uniform(-24.0, 24.0)
        yaw_skew = rng.uniform(-0.13, 0.13)
        pitch_skew = rng.uniform(-0.10, 0.10)
        shift_x, shift_y = 0.16, 0.16

    pw = w_frac * scene_w
    ph = pw / aspect
    hw, hh = pw * 0.5, ph * 0.5

    # Perspective trapezoid (yaw changes left/right heights; pitch changes top/bottom widths)
    tl = [-hw * (1.0 - pitch_skew), -hh * (1.0 - yaw_skew)]
    tr = [hw * (1.0 - pitch_skew), -hh * (1.0 + yaw_skew)]
    br = [hw * (1.0 + pitch_skew), hh * (1.0 + yaw_skew)]
    bl = [-hw * (1.0 + pitch_skew), hh * (1.0 - yaw_skew)]
    base = np.array([tl, tr, br, bl], dtype=np.float64)

    # Optional shear (camera viewing from side lane)
    if tier != "clean":
        sh_x = rng.uniform(-0.18, 0.18) if tier == "hard" else rng.uniform(-0.09, 0.09)
        base[:, 0] += sh_x * base[:, 1]

    rad = math.radians(rot_deg)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    pts = base @ R.T

    cx = scene_w * (0.5 + rng.uniform(-shift_x, shift_x))
    cy = scene_h * (0.52 + rng.uniform(-shift_y, shift_y))
    pts[:, 0] += cx
    pts[:, 1] += cy

    # Keep safely inside frame boundaries
    mx, my = 14.0, 14.0
    if pts[:, 0].min() < mx:
        pts[:, 0] += mx - pts[:, 0].min()
    if pts[:, 0].max() > scene_w - mx:
        pts[:, 0] -= pts[:, 0].max() - (scene_w - mx)
    if pts[:, 1].min() < my:
        pts[:, 1] += my - pts[:, 1].min()
    if pts[:, 1].max() > scene_h - my:
        pts[:, 1] -= pts[:, 1].max() - (scene_h - my)
    pts[:, 0] = np.clip(pts[:, 0], mx, scene_w - mx)
    pts[:, 1] = np.clip(pts[:, 1], my, scene_h - my)
    return pts.astype(np.float32)


def _apply_motion_blur(arr: np.ndarray, length: int = 5) -> np.ndarray:
    """Fast vectorized 1D horizontal motion blur (simulates moving vehicle)."""
    if length <= 1:
        return arr
    pad = length // 2
    padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    cs = np.cumsum(padded, axis=1)
    out = np.empty_like(arr)
    out[:, 0, :] = cs[:, length - 1, :] / length
    out[:, 1:, :] = (cs[:, length:, :] - cs[:, :-length, :]) / length
    return out


def render_plate_scene(
    rng: np.random.Generator,
    tier: str = "normal",
    plate_type: Optional[str] = None,
    plate_text: Optional[str] = None,
    scene_w: int = 512,
    scene_h: int = 320,
) -> Tuple[Image.Image, PlateGroundTruth, Image.Image]:
    """Generate full end-to-end synthetic road/vehicle license plate capture + GT."""
    if plate_type is None:
        plate_type = ("blue", "green", "yellow")[int(rng.choice(3, p=[0.50, 0.32, 0.18]))]
    if plate_text is None:
        plate_text = sample_plate_text(rng, plate_type)

    canon_plate = render_canonical_plate(plate_text, plate_type, rng)
    pw, ph = canon_plate.size
    src_outer = np.array([[0.0, 0.0], [pw - 1.0, 0.0], [pw - 1.0, ph - 1.0], [0.0, ph - 1.0]], dtype=np.float64)
    quad = _sample_plate_quad(rng, scene_w, scene_h, pw, ph, tier=tier)

    warped_plate = warp_perspective_pil(canon_plate, src_outer, quad.astype(np.float64), (scene_w, scene_h))
    mask_white = Image.new("L", (pw, ph), 255)
    warped_mask = warp_perspective_pil(mask_white, src_outer, quad.astype(np.float64), (scene_w, scene_h))

    bg = _generate_vehicle_scene_bg(rng, scene_w, scene_h, tier=tier)
    plate_arr = np.asarray(warped_plate, dtype=np.float32)
    mask_arr = np.asarray(warped_mask, dtype=np.float32) / 255.0

    # Recessed plate drop shadow
    sh = np.roll(np.asarray(warped_mask.filter(ImageFilter.GaussianBlur(radius=4)), dtype=np.float32) / 255.0, (3, 3), axis=(0, 1))
    bg = bg * (1.0 - 0.45 * sh[..., None])

    comp = bg * (1.0 - mask_arr[..., None]) + plate_arr * mask_arr[..., None]

    # Physical weather, lighting, shadow, night glare & motion degradations
    yy, xx = np.mgrid[0:scene_h, 0:scene_w].astype(np.float32)
    xn = xx / float(scene_w)
    yn = yy / float(scene_h)

    if tier != "clean":
        # 1. Exposure / nighttime low-light scaling
        if tier == "hard":
            exp_gain = rng.uniform(0.45, 1.15)
        else:
            exp_gain = rng.uniform(0.74, 1.12)
        gx = rng.uniform(-0.30, 0.30) if tier == "hard" else rng.uniform(-0.16, 0.16)
        gy = rng.uniform(-0.28, 0.28) if tier == "hard" else rng.uniform(-0.14, 0.14)
        illum = np.clip(exp_gain * (1.0 + gx * (xn - 0.5) + gy * (yn - 0.5)), 0.32, 1.25)
        comp = comp * illum[..., None]

        # 2. Cast shadow band across part of the plate
        if rng.random() < (0.78 if tier == "hard" else 0.35):
            ang = rng.uniform(0, 2 * math.pi)
            proj = (xn - 0.5) * math.cos(ang) + (yn - 0.5) * math.sin(ang)
            edge = rng.uniform(-0.15, 0.15)
            soft = rng.uniform(0.025, 0.07)
            band = 1.0 / (1.0 + np.exp(-(proj - edge) / soft))
            dark = rng.uniform(0.30, 0.50) if tier == "hard" else rng.uniform(0.14, 0.28)
            comp = comp * (1.0 - dark * band[..., None])

        # 3. Localized headlight / streetlamp specular glare bloom
        if rng.random() < (0.50 if tier == "hard" else 0.15):
            lx = rng.uniform(0.25, 0.75)
            ly = rng.uniform(0.25, 0.75)
            rad_g = rng.uniform(0.08, 0.18)
            glare = np.exp(-0.5 * (((xn - lx) / rad_g) ** 2 + ((yn - ly) / rad_g) ** 2))
            comp = comp + glare[..., None] * rng.uniform(45.0, 95.0)

        # 4. Directional horizontal motion blur (moving vehicle)
        if rng.random() < (0.55 if tier == "hard" else 0.20):
            comp = _apply_motion_blur(comp, length=int(rng.choice([3, 5]) if tier == "hard" else 3))

        # 5. Subtle rain streaks / mud specks in Hard weather
        if tier == "hard" and rng.random() < 0.45:
            for _ in range(int(rng.integers(14, 34))):
                rx = int(rng.integers(10, scene_w - 10))
                ry = int(rng.integers(10, scene_h - 24))
                rlen = int(rng.integers(8, 22))
                for k in range(rlen):
                    px_r = min(scene_w - 1, max(0, rx + k // 3))
                    py_r = min(scene_h - 1, ry + k)
                    comp[py_r, px_r] = comp[py_r, px_r] * 0.75 + 58.0

        # 6. Color balance + ISO noise
        wb = rng.uniform(0.90, 1.10, size=(1, 1, 3))
        noise = rng.uniform(4.5, 10.0) if tier == "hard" else rng.uniform(2.0, 5.0)
        comp = comp * wb + rng.normal(0.0, noise, size=comp.shape)

    scene = Image.fromarray(np.clip(comp, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if tier != "clean" and rng.random() < (0.45 if tier == "hard" else 0.20):
        scene = scene.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 0.95 if tier == "hard" else 0.6)))

    if tier != "clean":
        buf = io.BytesIO()
        q = int(rng.integers(54, 82) if tier == "hard" else rng.integers(74, 92))
        scene.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        scene = Image.open(buf).convert("RGB")

    gt = PlateGroundTruth(
        plate_text=plate_text,
        plate_type=plate_type,
        tier=tier,
        corners_px=quad,
        scene_w=scene_w,
        scene_h=scene_h,
    )
    return scene, gt, canon_plate
