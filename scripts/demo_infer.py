"""CLI inference demo: detect, rectify & recognize any Chinese license plate image."""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from plate_lpr.models import CRNNBiGRU, LPRNetLite, LPRNetSE, PlateCornerDSNT
from plate_lpr.pipeline import PlateNetPipeline, render_multi_plate_showcase
from plate_lpr.synth import PlateGroundTruth, render_plate_scene


def main() -> None:
    parser = argparse.ArgumentParser(description="PlateNet CLI End-to-End License Plate Recognizer")
    parser.add_argument("--image", type=str, default="", help="Path to vehicle image (empty = synthesize Hard green EV sample)")
    parser.add_argument("--type", type=str, default="green", choices=["blue", "green", "yellow"])
    parser.add_argument("--tier", type=str, default="hard", choices=["clean", "normal", "hard"])
    parser.add_argument("--arch", type=str, default="crnn", choices=["crnn", "lprse", "lprlite"], help="Stage-2 CTC recognizer")
    parser.add_argument("--out-img", type=str, default=os.path.join(ROOT, "outputs", "cli_plate_demo.png"))
    parser.add_argument("--out-json", type=str, default=os.path.join(ROOT, "outputs", "cli_plate_demo.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cm = PlateCornerDSNT()
    cm.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", "plate_corner_dsnt.pt"), map_location=device, weights_only=True))
    arch_map = {
        "crnn": (CRNNBiGRU, "plate_crnn_bigru.pt"),
        "lprse": (LPRNetSE, "plate_lprnet_se.pt"),
        "lprlite": (LPRNetLite, "plate_lprnet_lite.pt"),
    }
    cls_fn, ckpt_name = arch_map[args.arch]
    rm = cls_fn()
    rm.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", ckpt_name), map_location=device, weights_only=True))
    pipe = PlateNetPipeline(cm, rm, device=device)

    if args.image:
        scene = Image.open(args.image).convert("RGB")
        res = pipe.predict(scene, use_rectification=True)
        gt_stub = PlateGroundTruth(res.grammar_text, args.type, args.tier, res.pred_corners_px, scene.size[0], scene.size[1])
        vis = render_multi_plate_showcase([(scene, gt_stub, res)])
    else:
        rng = np.random.default_rng(202612)
        scene, gt, _ = render_plate_scene(rng, tier=args.tier, plate_type=args.type)
        res = pipe.predict(scene, use_rectification=True)
        vis = render_multi_plate_showcase([(scene, gt, res)])

    os.makedirs(os.path.dirname(args.out_img), exist_ok=True)
    vis.save(args.out_img)
    payload = {
        "raw_ctc_text": res.raw_text,
        "grammar_text": res.grammar_text,
        "confidence": round(res.confidence, 4),
        "corners_px": np.round(res.pred_corners_px, 2).tolist(),
        "latency_ms": res.latency_ms,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Predicted: {res.grammar_text} (raw: {res.raw_text}) | Conf: {res.confidence * 100:.1f}% | Total: {res.latency_ms['total']:.1f} ms")


if __name__ == "__main__":
    main()
