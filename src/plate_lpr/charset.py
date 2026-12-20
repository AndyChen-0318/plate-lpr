"""GA 36-2018 Chinese license plate vocabulary & syntax-constrained CTC decoding."""

from typing import List, Sequence, Tuple

import numpy as np

# Index 0 is reserved for CTC <blank>
BLANK_IDX = 0

PROVINCES = (
    "京", "津", "沪", "渝", "冀", "豫", "云", "辽", "黑", "湘",
    "皖", "鲁", "新", "苏", "浙", "赣", "鄂", "桂", "甘", "晋",
    "蒙", "陕", "吉", "闽", "贵", "粤", "青", "藏", "川", "宁", "琼",
)

# 24 uppercase letters (I and O are excluded by Chinese GA 36-2018 license plate standard)
LETTERS = (
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
)

DIGITS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")

# Full 65-char vocabulary (31 provinces + 24 letters + 10 digits) + index 0 blank = 66 CTC classes
CHARS: Tuple[str, ...] = ("<blank>",) + PROVINCES + LETTERS + DIGITS
NUM_CLASSES = len(CHARS)  # 66

CHAR_TO_IDX = {ch: i for i, ch in enumerate(CHARS)}
IDX_TO_CHAR = {i: ch for i, ch in enumerate(CHARS)}

PROVINCE_START, PROVINCE_END = 1, 1 + len(PROVINCES)          # [1, 32)
LETTER_START, LETTER_END = PROVINCE_END, PROVINCE_END + len(LETTERS)  # [32, 56)
DIGIT_START, DIGIT_END = LETTER_END, NUM_CLASSES              # [56, 67)
ALNUM_INDICES = list(range(LETTER_START, NUM_CLASSES))

PLATE_TYPES = ("blue", "green", "yellow")
PLATE_TYPES_ZH = {"blue": "蓝牌 (7位)", "green": "新能源绿牌 (8位)", "yellow": "黄牌 (7位)"}

# Canonical rectified plate strip size (W=160, H=48 -> 3.33:1 aspect; 40 CTC time steps!)
RECT_W = 160
RECT_H = 48
RECT_CORNERS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (float(RECT_W - 1), 0.0),
    (float(RECT_W - 1), float(RECT_H - 1)),
    (0.0, float(RECT_H - 1)),
)


def encode_plate_text(text: str) -> List[int]:
    """Encode a 7- or 8-char plate string into CTC target indices (1..66)."""
    return [CHAR_TO_IDX[ch] for ch in text]


def ctc_greedy_decode(probs: np.ndarray) -> Tuple[str, float, List[Tuple[int, int, float]]]:
    """Standard CTC greedy decoding: argmax per step -> collapse repeats -> drop blanks.

    Args:
        probs: (T, NUM_CLASSES) float32 Softmax probability matrix.

    Returns:
        text: Decoded plate string.
        conf: Mean peak confidence over emitted characters.
        spans: List of (peak_t, class_idx, prob) for each emitted character.
    """
    t_steps = probs.shape[0]
    best_ids = probs.argmax(axis=1)
    best_ps = probs[np.arange(t_steps), best_ids]

    chars: List[str] = []
    spans: List[Tuple[int, int, float]] = []
    prev = BLANK_IDX
    cur_peak_t = -1
    cur_peak_p = 0.0
    cur_cls = BLANK_IDX

    for t in range(t_steps):
        cid = int(best_ids[t])
        p = float(best_ps[t])
        if cid != BLANK_IDX:
            if cid == prev:
                if p > cur_peak_p:
                    cur_peak_p = p
                    cur_peak_t = t
            else:
                if cur_cls != BLANK_IDX:
                    chars.append(IDX_TO_CHAR[cur_cls])
                    spans.append((cur_peak_t, cur_cls, cur_peak_p))
                cur_cls = cid
                cur_peak_t = t
                cur_peak_p = p
        else:
            if cur_cls != BLANK_IDX:
                chars.append(IDX_TO_CHAR[cur_cls])
                spans.append((cur_peak_t, cur_cls, cur_peak_p))
                cur_cls = BLANK_IDX
        prev = cid

    if cur_cls != BLANK_IDX:
        chars.append(IDX_TO_CHAR[cur_cls])
        spans.append((cur_peak_t, cur_cls, cur_peak_p))

    mean_conf = float(np.mean([s[2] for s in spans])) if spans else 0.0
    return "".join(chars), mean_conf, spans


def ctc_grammar_decode(probs: np.ndarray) -> Tuple[str, float]:
    """Syntax-constrained CTC decoding enforcing GA 36-2018 plate grammar.

    Position 0 -> 31 Provinces only.
    Position 1 -> 24 Letters (A-Z excluding I/O) only.
    Positions 2..end -> Letters + Digits only (no stray Chinese characters).
    Uses segment-level probability aggregation over CTC emission spans!
    """
    t_steps = probs.shape[0]
    best_ids = probs.argmax(axis=1)

    # Extract contiguous non-blank segments (or collapse repeated same-class runs)
    segments: List[List[int]] = []
    cur: List[int] = []
    prev = BLANK_IDX
    for t in range(t_steps):
        cid = int(best_ids[t])
        if cid == BLANK_IDX:
            if cur:
                segments.append(cur)
                cur = []
        else:
            if cur and cid != prev:
                segments.append(cur)
                cur = [t]
            else:
                cur.append(t)
        prev = cid
    if cur:
        segments.append(cur)

    # Keep at most 8 highest-energy segments if stray noise spikes occur
    if len(segments) > 8:
        seg_scores = [float((1.0 - probs[seg, BLANK_IDX]).max()) for seg in segments]
        keep_idx = sorted(np.argsort(seg_scores)[-8:].tolist())
        segments = [segments[i] for i in keep_idx]

    out_chars: List[str] = []
    confs: List[float] = []
    for pos, seg in enumerate(segments):
        seg_p = probs[seg].mean(axis=0)  # average distribution over emission span
        if pos == 0:
            sub = seg_p[PROVINCE_START:PROVINCE_END]
            cid = PROVINCE_START + int(np.argmax(sub))
        elif pos == 1:
            sub = seg_p[LETTER_START:LETTER_END]
            cid = LETTER_START + int(np.argmax(sub))
        else:
            sub = seg_p[LETTER_START:NUM_CLASSES]
            cid = LETTER_START + int(np.argmax(sub))
        out_chars.append(IDX_TO_CHAR[cid])
        confs.append(float(probs[seg, cid].max()))

    mean_conf = float(np.mean(confs)) if confs else 0.0
    return "".join(out_chars), mean_conf


def edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance for character error rate (CER) evaluation."""
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[lb]
