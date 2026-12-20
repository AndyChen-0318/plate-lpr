"""Generate publication-grade dark-theme CTC heatmap & ablation charts for PlateNet."""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT_DIR = os.path.join(ROOT, "outputs")

from plate_lpr.charset import CHARS

BG = "#0a0b14"
CARD = "#111322"
GRID = "#232742"
TEXT = "#eef1f8"
MUTED = "#94a0b8"
VIOLET = "#8b5cf6"
VIOLET_LT = "#a78bfa"
CYAN = "#38bdf8"
GREEN = "#34d399"
AMBER = "#fbbf24"
RED = "#f43f5e"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def style_ax(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(CARD)
    ax.set_title(title, color=TEXT, fontsize=12.5, fontweight="bold", pad=11)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#333a5c")
    ax.grid(color=GRID, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def plot_fig2_ctc_heatmap() -> None:
    """Visualize 40-timestep CTC probability alignment directly below the rectified 8-char EV plate."""
    with open(os.path.join(OUT_DIR, "ctc_demo_payload.json"), "r", encoding="utf-8") as f:
        d = json.load(f)
    strip = np.asarray(Image.open(os.path.join(OUT_DIR, "ctc_demo_ev_strip.png")).convert("RGB"))
    probs = np.array(d["probs"], dtype=np.float32)  # (40, 66)
    spans = d["spans"]  # list of [peak_t, cls_idx, prob]

    # Collect unique rows: <blank> (0) + emitted character classes in left-to-right order
    row_ids = [0]
    row_lbls = ["<blank>"]
    for _, cid, _ in spans:
        if cid not in row_ids:
            row_ids.append(cid)
            row_lbls.append(CHARS[cid])

    sub_mat = probs[:, row_ids].T  # (R, 40)

    fig = plt.figure(figsize=(13.6, 7.6), dpi=150)
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 2.35, 1.35], hspace=0.34)
    fig.suptitle(
        f"CRNN-BiGRU + CTC 无切分序列对齐热力图（新能源 8 位绿牌：{d['pred_text']} | 置信度 {d['confidence']*100:.1f}%）",
        color=TEXT,
        fontsize=14.2,
        fontweight="bold",
        y=0.975,
    )

    # Row 1: Rectified 160x48 Plate Strip aligned to x in [-0.5, 39.5]
    ax0 = fig.add_subplot(gs[0])
    ax0.set_facecolor(CARD)
    ax0.imshow(strip, extent=[-0.5, 39.5, 0, 1], aspect="auto")
    for peak_t, cid, p in spans:
        ax0.axvline(peak_t, color=CYAN, linestyle="--", lw=1.3, alpha=0.85)
        ax0.text(
            peak_t, 1.06, f"{CHARS[cid]}", ha="center", va="bottom",
            color=GREEN, fontsize=11.5, fontweight="bold",
        )
    ax0.set_xlim(-0.5, 39.5)
    ax0.set_ylim(0, 1.32)
    ax0.set_yticks([])
    ax0.set_xticks(range(0, 40, 5))
    ax0.tick_params(colors=MUTED, labelsize=8.5)
    ax0.set_title("① DLT 透视拉正后的 160×48 车牌条带（青色虚线 = CTC 自动定位的字符发射峰值）", color=VIOLET_LT, fontsize=11, pad=6)
    for sp in ax0.spines.values():
        sp.set_color("#333a5c")

    # Row 2: CTC Probability Heatmap (R x 40)
    ax1 = fig.add_subplot(gs[1])
    style_ax(ax1, "② CTC 40 时间步 × 激活字符概率热力图（无需任何字符切分，斜对角亮斑自然对齐 8 个字符）", ylabel="CTC 词表类别")
    ax1.grid(False)
    cmap = LinearSegmentedColormap.from_list("ctc_dark", ["#111322", "#3b1d7a", "#8b5cf6", "#38bdf8", "#34d399"])
    im = ax1.imshow(sub_mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0, extent=[-0.5, 39.5, len(row_ids) - 0.5, -0.5])
    ax1.set_yticks(range(len(row_ids)))
    ax1.set_yticklabels(row_lbls, color=TEXT, fontsize=10, fontweight="bold")
    ax1.set_xticks(range(0, 40, 2))
    cbar = fig.colorbar(im, ax=ax1, pad=0.015, aspect=22)
    cbar.set_label("Softmax 概率", color=MUTED, fontsize=9)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)

    # Row 3: Waveform of P(<blank>) vs Max Non-Blank Character Probability
    ax2 = fig.add_subplot(gs[2])
    style_ax(ax2, "③ CTC 帧级发射波形：Blank 分隔谷底与非空字符尖峰交替出现", xlabel="水平卷积特征时间步 t (0 .. 39)", ylabel="概率")
    t_arr = np.arange(40)
    p_blank = probs[:, 0]
    p_nonblank = probs[:, 1:].max(axis=1)
    ax2.plot(t_arr, p_blank, color="#64748b", linestyle="--", lw=1.8, label="P(<blank>) 分隔符概率")
    ax2.fill_between(t_arr, 0, p_nonblank, color=CYAN, alpha=0.22)
    ax2.plot(t_arr, p_nonblank, color=CYAN, lw=2.3, label="max P(char) 字符发射概率")
    for peak_t, cid, p in spans:
        ax2.scatter([peak_t], [p], color=GREEN, s=34, zorder=5)
    ax2.set_xlim(-0.5, 39.5)
    ax2.set_ylim(-0.04, 1.12)
    ax2.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.8, loc="upper right", ncol=2)

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    out = os.path.join(OUT_DIR, "fig2_ctc_alignment_heatmap.png")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3_ablations(m: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f"PlateNet 全流程消融实验与训练收敛曲线（{m['dataset']['test_scenes']} 场景分级盲测：蓝牌 / 新能源 8 位绿牌 / 黄牌）",
        color=TEXT,
        fontsize=14.6,
        fontweight="bold",
        y=0.975,
    )

    e2e = m["ablation2_e2e"]
    keys = ["unrect_crnn", "dlt_lpr_lite", "dlt_lpr_se_raw", "dlt_crnn"]
    short = ["无拉正\nCRNN", "DLT +\nLPR-Lite", "DLT +\nLPR-SE", "DLT +\nCRNN-BiGRU"]
    colors = ["#64748b", VIOLET_LT, CYAN, GREEN]

    # (1,1) End-to-End Plate Accuracy by Difficulty Tier
    ax = axes[0, 0]
    style_ax(ax, "① 不同难度场景整牌完全匹配率（↑ 越高越好）", ylabel="整牌完全匹配率 Plate Acc (%)")
    tiers = ["clean", "normal", "hard"]
    t_lbls = ["Clean (卡口正面)", "Normal (常规道路)", "Hard (夜拍/强倾角/模糊)"]
    x = np.arange(len(tiers))
    w = 0.19
    for idx, (k, lbl, col) in enumerate(zip(keys, short, colors)):
        vals = [e2e[k]["by_tier"][t]["plate_acc"] * 100.0 for t in tiers]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w * 0.90, label=lbl.replace("\n", " "), color=col, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", color=col, fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(t_lbls, color=TEXT, fontsize=9.2)
    ax.set_ylim(0, 112.0)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0, loc="lower left", ncol=2)

    # (1,2) Multi-Type Breakdown (Blue 7 / Green 8 / Yellow 7 / Province Chinese)
    ax = axes[0, 1]
    style_ax(ax, "② 多车型车牌与省级汉字分项精度对比（全量 600 场景）", ylabel="准确率 (%)")
    cats = ["蓝牌 (7位)", "新能源绿牌 (8位)", "黄牌 (7位)", "省级汉字 (31类)"]
    x2 = np.arange(len(cats))
    for idx, (k, lbl, col) in enumerate(zip(keys, ["无拉正 CRNN", "DLT+LPR-Lite", "DLT+LPR-SE", "DLT+CRNN (旗舰)"], colors)):
        o = e2e[k]
        vals = [
            o["by_type"]["blue"]["plate_acc"] * 100.0,
            o["by_type"]["green"]["plate_acc"] * 100.0,
            o["by_type"]["yellow"]["plate_acc"] * 100.0,
            o["overall"]["province_acc"] * 100.0,
        ]
        bars = ax.bar(x2 + (idx - 1.5) * 0.19, vals, width=0.175, label=lbl, color=col, alpha=0.92)
        if k in ("dlt_lpr_lite", "dlt_lpr_se_raw", "dlt_crnn"):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", color=col, fontsize=7.4, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, color=TEXT, fontsize=9.0)
    ax.set_ylim(0, 112.0)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0, loc="lower right", ncol=2)

    # (2,1) Stage-1 Corner Localization Convergence
    ax = axes[1, 0]
    style_ax(ax, "③ Stage 1 车牌四角点定位验证误差收敛（512×320 尺度）", xlabel="Epoch", ylabel="平均角点误差 (px ↓)")
    h_fc = m["training"]["corner_fc"]["history"]["val_err_px"]
    h_dsnt = m["training"]["corner_dsnt"]["history"]["val_err_px"]
    ep1 = np.arange(1, len(h_fc) + 1)
    ax.plot(ep1, h_fc, color=AMBER, lw=2.2, label=f"PlateCorner-FC 基线 (Best {min(h_fc):.2f} px)")
    ax.plot(ep1, h_dsnt, color=CYAN, lw=2.5, label=f"PlateCorner-DSNT + CoordConv (Best {min(h_dsnt):.2f} px)")
    ax.fill_between(ep1, h_dsnt, h_fc, color=CYAN, alpha=0.08)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9, loc="upper right")

    # (2,2) Stage-2 CTC Validation Plate Accuracy Convergence
    ax = axes[1, 1]
    style_ax(ax, "④ Stage 2 CTC 识别验证集整牌准确率收敛（1,000 卷条带）", xlabel="Epoch", ylabel="Validation Plate Acc (%)")
    for k, lbl, col, ls in [
        ("lpr_lite", "LPRNet-Lite (无 RNN 基线)", VIOLET_LT, "-."),
        ("lpr_se", "LPRNet-SE (CoordX+多尺度SE)", CYAN, "--"),
        ("crnn", "CRNN-BiGRU (旗舰全序列建模)", GREEN, "-"),
    ]:
        vals = [v * 100.0 for v in m["training"][k]["history"]["val_plate_acc"]]
        ax.plot(np.arange(1, len(vals) + 1), vals, color=col, lw=2.5 if k == "crnn" else 2.1, linestyle=ls, label=f"{lbl} (Best {max(vals):.2f}%)")
    ax.set_ylim(-2, 105)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.6, loc="lower right")

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    out = os.path.join(OUT_DIR, "fig3_lpr_ablation_benchmarks.png")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_engineering(m: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f"PlateNet 逐位字符精度、消融增益与硬件推理耗时基准（{m['hardware']['gpu_name']}）",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    e2e = m["ablation2_e2e"]

    # (1) Character Position Accuracy Profile (Pos 0 Province -> Pos 7 EV Tail)
    ax = axes[0]
    style_ax(ax, "① 逐字符位置准确率分布（Pos 0=汉字 … Pos 7=绿牌末位）", xlabel="车牌字符槽位", ylabel="逐位准确率 (%)")
    pos_x = np.arange(8)
    pos_lbls = ["P0\n汉字", "P1\n字母", "P2", "P3", "P4", "P5", "P6", "P7\n(绿牌)"]
    for k, lbl, col, mk in [
        ("unrect_crnn", "无透视拉正 CRNN", "#64748b", "^"),
        ("dlt_lpr_lite", "DLT + LPRNet-Lite", VIOLET_LT, "D"),
        ("dlt_lpr_se_raw", "DLT + LPRNet-SE", CYAN, "s"),
        ("dlt_crnn", "DLT + CRNN-BiGRU (旗舰)", GREEN, "o"),
    ]:
        vals = [v * 100.0 for v in e2e[k]["pos_acc"]]
        ax.plot(pos_x, vals, color=col, marker=mk, ms=5.2, lw=2.3, label=lbl)
    ax.set_xticks(pos_x)
    ax.set_xticklabels(pos_lbls, color=TEXT, fontsize=8.2)
    min_p = min(min(e2e[k]["pos_acc"]) for k in ("unrect_crnn", "dlt_lpr_lite", "dlt_crnn")) * 100.0
    ax.set_ylim(max(0, min_p - 10), 104.5)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0, loc="lower right")

    # (2) Component-by-Component Gain on Hard-Stress Plate Acc
    ax = axes[1]
    style_ax(ax, "② Hard 困难集各架构消融对比（200 困难场景）", ylabel="Hard 整牌完全匹配率 (%)")
    step_keys = ["unrect_crnn", "dlt_lpr_lite", "dlt_lpr_se_raw", "dlt_crnn"]
    step_lbls = ["无拉正\nCRNN", "DLT +\nLPR-Lite", "DLT +\nLPR-SE", "DLT +\nCRNN-BiGRU"]
    step_vals = [e2e[k]["by_tier"]["hard"]["plate_acc"] * 100.0 for k in step_keys]
    step_cols = ["#64748b", VIOLET_LT, CYAN, GREEN]
    bars = ax.bar(np.arange(len(step_keys)), step_vals, width=0.52, color=step_cols, alpha=0.92)
    for b, v in zip(bars, step_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.1f}%", ha="center", va="bottom", color=TEXT, fontsize=9.0, fontweight="bold")
    ax.set_xticks(np.arange(len(step_keys)))
    ax.set_xticklabels(step_lbls, color=TEXT, fontsize=8.6)
    ax.set_ylim(0, max(step_vals) + 16)

    # (3) Hardware Latency Breakdown (CRNN vs LPRNet-SE on CPU / GPU FP32 / FP16)
    ax = axes[2]
    style_ax(ax, "③ 单帧端到端推理耗时与吞吐率对比", xlabel="单帧耗时 (ms ↓)")
    lat = m["ablation4_latency"]
    hw_keys = [k for k in ("cpu_crnn", "cpu_lprse", "gpu_fp32_crnn", "gpu_fp32_lprse", "gpu_fp16_lprse") if k in lat]
    hw_lbls = {
        "cpu_crnn": "CPU\nCRNN",
        "cpu_lprse": "CPU\nLPR-SE",
        "gpu_fp32_crnn": "4060Ti FP32\nCRNN",
        "gpu_fp32_lprse": "4060Ti FP32\nLPR-SE",
        "gpu_fp16_lprse": "4060Ti FP16\nLPR-SE",
    }
    y = np.arange(len(hw_keys))
    left = np.zeros(len(hw_keys))
    for sk, slbl, col in [
        ("corner_det", "Stage1 角点", VIOLET),
        ("rectify", "DLT 拉正", CYAN),
        ("ctc_rec", "Stage2 CTC", GREEN),
    ]:
        vals = np.array([lat[hk][sk] for hk in hw_keys])
        ax.barh(y, vals, left=left, height=0.52, label=slbl, color=col, alpha=0.92)
        left += vals
    for idx, hk in enumerate(hw_keys):
        tot = lat[hk]["total"]
        fps = lat[hk]["fps"]
        ax.text(tot + max(left) * 0.02, idx, f"{tot:.1f} ms ({fps:.0f} FPS)", va="center", color=TEXT, fontsize=8.2, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([hw_lbls[k] for k in hw_keys], color=TEXT, fontsize=8.2)
    ax.set_ylim(-0.6, len(hw_keys) - 0.1)
    ax.set_xlim(0, max(left) * 1.50)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.8, loc="upper right")

    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    out = os.path.join(OUT_DIR, "fig4_lpr_error_and_latency.png")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    with open(os.path.join(OUT_DIR, "metrics.json"), "r", encoding="utf-8") as f:
        m = json.load(f)
    plot_fig2_ctc_heatmap()
    plot_fig3_ablations(m)
    plot_fig4_engineering(m)


if __name__ == "__main__":
    main()
