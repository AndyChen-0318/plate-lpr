"""PyTorch models for PlateNet: Stage-1 CornerNet (FC vs DSNT) & Stage-2 CTC Recognizers."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .charset import NUM_CLASSES


def append_coord_2d(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
    xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    return torch.cat([x, xx, yy], dim=1)


def append_coord_x(x: torch.Tensor) -> torch.Tensor:
    """Append explicit horizontal x-coordinate channel in [-1, 1] for plate positional grammar."""
    b, _, h, w = x.shape
    xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    return torch.cat([x, xx], dim=1)


class ConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k=3, s=1, p=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class ResSEBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride=1, use_se: bool = True):
        super().__init__()
        self.conv1 = ConvBNAct(c_in, c_out, k=3, s=stride, p=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.se = SEBlock(c_out) if use_se else nn.Identity()
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
            if stride != 1 or c_in != c_out
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.se(self.conv2(self.conv1(x))) + self.shortcut(x))


# =====================================================================
# Stage 1: License Plate 4-Corner Localization (192x256 RGB -> 4 Corners)
# =====================================================================

class PlateCornerFC(nn.Module):
    """Baseline Stage-1 corner regressor: standard CNN + GlobalAvgPool + FC."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBNAct(3, 24, k=3, s=2, p=1),
            ResSEBlock(24, 40, stride=2, use_se=False),
            ResSEBlock(40, 64, stride=2, use_se=False),
            ResSEBlock(64, 96, stride=2, use_se=False),
            ResSEBlock(96, 128, stride=2, use_se=False),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 8),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return self.head(self.backbone(x)).view(-1, 4, 2), None


class PlateCornerDSNT(nn.Module):
    """Ours Stage-1 plate corner localizer: CoordConv FPN + 48x64 Spatial Soft-Argmax (DSNT)."""

    def __init__(self, hm_h: int = 48, hm_w: int = 64):
        super().__init__()
        self.hm_h = hm_h
        self.hm_w = hm_w
        self.stem = ConvBNAct(5, 24, k=3, s=2, p=1)            # 96x128
        self.enc1 = ResSEBlock(24, 40, stride=2, use_se=True)  # 48x64
        self.enc2 = ResSEBlock(40, 64, stride=2, use_se=True)  # 24x32
        self.enc3 = ResSEBlock(64, 96, stride=2, use_se=True)  # 12x16
        self.bottleneck = nn.Sequential(
            ResSEBlock(98, 128, stride=2, use_se=True),        # 6x8
            ResSEBlock(128, 128, stride=1, use_se=True),
        )
        self.dec3 = ConvBNAct(128 + 96, 80, k=3, s=1, p=1)
        self.dec2 = ConvBNAct(80 + 64, 56, k=3, s=1, p=1)
        self.dec1 = nn.Sequential(
            ConvBNAct(56 + 40, 40, k=3, s=1, p=1),
            ResSEBlock(40, 40, stride=1, use_se=True),
        )
        self.hm_head = nn.Conv2d(40, 4, kernel_size=1)

        gx = (torch.arange(hm_w, dtype=torch.float32) + 0.5) / float(hm_w)
        gy = (torch.arange(hm_h, dtype=torch.float32) + 0.5) / float(hm_h)
        self.register_buffer("grid_x", gx.view(1, 1, 1, hm_w))
        self.register_buffer("grid_y", gy.view(1, 1, hm_h, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c0 = self.stem(append_coord_2d(x))
        e1 = self.enc1(c0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(append_coord_2d(e3))

        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        logits = self.hm_head(d1)  # (B, 4, 48, 64)
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        exp_x = (probs * self.grid_x).sum(dim=(2, 3))
        exp_y = (probs * self.grid_y).sum(dim=(2, 3))
        return torch.stack([exp_x, exp_y], dim=-1), probs


def plate_dsnt_loss(
    pred_coords: torch.Tensor,
    pred_hm: torch.Tensor,
    gt_coords: torch.Tensor,
    sigma: float = 0.04,
) -> torch.Tensor:
    coord_loss = F.smooth_l1_loss(pred_coords, gt_coords, beta=0.02)
    _, _, hh, hw = pred_hm.shape
    gx = ((torch.arange(hw, device=pred_coords.device, dtype=pred_coords.dtype) + 0.5) / float(hw)).view(1, 1, 1, hw)
    gy = ((torch.arange(hh, device=pred_coords.device, dtype=pred_coords.dtype) + 0.5) / float(hh)).view(1, 1, hh, 1)
    tx = gt_coords[:, :, 0].view(-1, 4, 1, 1)
    ty = gt_coords[:, :, 1].view(-1, 4, 1, 1)
    target = torch.exp(-0.5 * ((gx - tx) ** 2 + (gy - ty) ** 2) / (sigma ** 2))
    target = target / target.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    kl = F.kl_div(pred_hm.clamp_min(1e-8).log(), target, reduction="batchmean")
    return coord_loss + 0.015 * kl


# =====================================================================
# Stage 2: Segmentation-Free CTC Plate Recognizers (48x160 RGB -> T=40 x 67)
# =====================================================================

class CRNNBiGRU(nn.Module):
    """Classic CRNN baseline: CNN backbone + 2-layer BiGRU + CTC head (T=40 steps)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.cnn = nn.Sequential(
            ConvBNAct(3, 32, k=3, s=1, p=1),       # 48x160
            nn.MaxPool2d(kernel_size=2, stride=2), # 24x80
            ConvBNAct(32, 64, k=3, s=1, p=1),
            nn.MaxPool2d(kernel_size=2, stride=2), # 12x40
            ConvBNAct(64, 128, k=3, s=1, p=1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 6x40
            ConvBNAct(128, 160, k=3, s=1, p=1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 3x40
            ConvBNAct(160, 192, k=(3, 1), s=1, p=0),          # 1x40
        )
        self.rnn = nn.GRU(
            input_size=192,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.15,
        )
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).squeeze(2)       # (B, 192, 40)
        seq = f.permute(2, 0, 1)         # (40, B, 192)
        out, _ = self.rnn(seq)           # (40, B, 256)
        return self.head(out)            # (40, B, 67) raw logits


class SmallBasicBlock(nn.Module):
    """LPRNet asymmetric factorized Small-Basic-Block (3x1 + 1x3 strokes) with optional SE."""

    def __init__(self, c_in: int, c_out: int, use_se: bool = False):
        super().__init__()
        mid = max(16, c_out // 4)
        self.block = nn.Sequential(
            nn.Conv2d(c_in, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.se = SEBlock(c_out) if use_se else nn.Identity()
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, kernel_size=1, bias=False), nn.BatchNorm2d(c_out))
            if c_in != c_out
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.se(self.block(x)) + self.skip(x))


class LPRNetLite(nn.Module):
    """Zero-RNN LPRNet baseline: SmallBasicBlocks + wide horizontal context conv -> CTC (T=40)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.stage1 = nn.Sequential(
            ConvBNAct(3, 48, k=3, s=1, p=1),
            nn.MaxPool2d(kernel_size=2, stride=2),            # 24x80
            SmallBasicBlock(48, 96, use_se=False),
        )
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),            # 12x40
            SmallBasicBlock(96, 160, use_se=False),
            SmallBasicBlock(160, 160, use_se=False),
        )
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 6x40
            SmallBasicBlock(160, 224, use_se=False),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 3x40
            nn.Dropout2d(0.15),
            ConvBNAct(224, 224, k=(3, 1), s=1, p=0),          # 1x40
            ConvBNAct(224, 224, k=(1, 9), s=1, p=(0, 4)),     # wide horizontal context
        )
        self.head = nn.Conv2d(224, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stage3(self.stage2(self.stage1(x)))          # (B, 224, 1, 40)
        logits = self.head(f).squeeze(2).permute(2, 0, 1)     # (40, B, 67)
        return logits


class LPRNetSE(nn.Module):
    """Ours Stage-2 Recognizer: CoordX-Stem + Multi-Scale SE-SmallBasic Pyramid + Temporal Context (T=40).

    Key upgrades over LPRNet-Lite:
      1. Explicit horizontal coordinate channel (CoordX) encodes left-to-right plate syntax.
      2. Squeeze-and-Excitation (SE) channel attention inside every SmallBasicBlock.
      3. Multi-scale pyramid skip fusion preserves fine strokes for complex Chinese province radicals
         (e.g. 赣/藏/鄂/豫) alongside wide 1x13 context features.
      4. Zero RNN -> ultra-fast parallel GPU & CPU inference!
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(4, 48, k=3, s=1, p=1),                  # 48x160 (3 RGB + 1 CoordX)
            nn.MaxPool2d(kernel_size=2, stride=2),            # 24x80
        )
        self.b1 = SmallBasicBlock(48, 96, use_se=True)        # 24x80 (fine Chinese stroke skip!)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)    # 12x40
        self.b2 = nn.Sequential(
            SmallBasicBlock(96, 160, use_se=True),
            SmallBasicBlock(160, 160, use_se=True),
        )                                                     # 12x40 (mid-level skip!)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # 6x40
        self.b3 = nn.Sequential(
            SmallBasicBlock(160, 224, use_se=True),
            SmallBasicBlock(224, 224, use_se=True),
        )                                                     # 6x40

        # Multi-scale vertical pooling to (1, 40) + channel fusion (96 + 160 + 224 = 480)
        self.fuse = nn.Sequential(
            nn.Dropout2d(0.15),
            ConvBNAct(96 + 160 + 224, 256, k=1, s=1, p=0),
            ConvBNAct(256, 256, k=(1, 13), s=1, p=(0, 6)),    # wide multi-character context
            ConvBNAct(256, 256, k=(1, 5), s=1, p=(0, 2)),
            nn.Dropout2d(0.10),
        )
        self.head = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_c = append_coord_x(x)
        f1 = self.b1(self.stem(x_c))                          # (B, 96, 24, 80)
        f2 = self.b2(self.pool2(f1))                          # (B, 160, 12, 40)
        f3 = self.b3(self.pool3(f2))                          # (B, 224, 6, 40)

        # Align all 3 scales cleanly to (1, 40) via Avg+Max hybrid pooling
        p1 = F.adaptive_avg_pool2d(f1, (1, 40)) + 0.5 * F.adaptive_max_pool2d(f1, (1, 40))
        p2 = F.adaptive_avg_pool2d(f2, (1, 40)) + 0.5 * F.adaptive_max_pool2d(f2, (1, 40))
        p3 = F.adaptive_avg_pool2d(f3, (1, 40)) + 0.5 * F.adaptive_max_pool2d(f3, (1, 40))

        cat = torch.cat([p1, p2, p3], dim=1)                  # (B, 480, 1, 40)
        seq = self.fuse(cat)                                  # (B, 256, 1, 40)
        logits = self.head(seq).squeeze(2).permute(2, 0, 1)   # (40, B, 67)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
