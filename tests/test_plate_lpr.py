"""Unit tests for PlateNet charset, CTC decoding, DLT homography, CCPD parser & models."""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from plate_lpr.ccpd import parse_ccpd_filename
from plate_lpr.charset import (
    CHAR_TO_IDX,
    NUM_CLASSES,
    ctc_grammar_decode,
    ctc_greedy_decode,
    edit_distance,
    encode_plate_text,
)
from plate_lpr.geometry import apply_homography_points, polygon_iou, rectify_plate, solve_homography
from plate_lpr.models import (
    CRNNBiGRU,
    LPRNetLite,
    LPRNetSE,
    PlateCornerDSNT,
    PlateCornerFC,
    plate_dsnt_loss,
)
from plate_lpr.synth import render_plate_scene


class TestPlateNet(unittest.TestCase):
    def test_charset_and_ctc_decoders(self):
        self.assertEqual(NUM_CLASSES, 66)
        ids = encode_plate_text("鄂AD12886")
        self.assertEqual(len(ids), 8)

        # Build synthetic CTC probability matrix with duplicate digit '8' separated by <blank>
        probs = np.full((40, NUM_CLASSES), 1e-4, dtype=np.float32)
        probs[:, 0] = 0.99  # blank everywhere by default
        positions = [2, 7, 12, 17, 22, 27, 32, 36]
        for pos, cid in zip(positions, ids):
            probs[pos : pos + 2, 0] = 0.01
            probs[pos : pos + 2, cid] = 0.98
        raw, conf, spans = ctc_greedy_decode(probs)
        gram, gconf = ctc_grammar_decode(probs)
        self.assertEqual(raw, "鄂AD12886")
        self.assertEqual(gram, "鄂AD12886")
        self.assertGreater(conf, 0.95)
        self.assertEqual(len(spans), 8)
        self.assertEqual(edit_distance("鄂AD12886", "鄂AD12885"), 1)

    def test_ccpd_filename_parser(self):
        sample = "025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg"
        ann = parse_ccpd_filename(sample)
        self.assertIsNotNone(ann)
        self.assertEqual(ann.plate_text, "皖AY339S")
        self.assertEqual(ann.corners_px.shape, (4, 2))
        self.assertEqual(ann.plate_type, "blue")

    def test_homography_and_multi_type_synthesis(self):
        src = np.array([[0, 0], [159, 0], [159, 47], [0, 47]], dtype=np.float64)
        dst = np.array([[80, 70], [340, 95], [328, 175], [68, 148]], dtype=np.float64)
        H = solve_homography(src, dst)
        self.assertLess(float(np.abs(apply_homography_points(H, src) - dst).max()), 1e-9)
        self.assertAlmostEqual(polygon_iou(dst / 512.0, dst / 512.0), 1.0, places=3)

        rng = np.random.default_rng(7)
        for ptype, expected_len in (("blue", 7), ("green", 8), ("yellow", 7)):
            sc, gt, _ = render_plate_scene(rng, tier="hard", plate_type=ptype)
            self.assertEqual(sc.size, (512, 320))
            self.assertEqual(len(gt.plate_text), expected_len)
            rect = rectify_plate(sc, gt.corners_px)
            self.assertEqual(rect.size, (160, 48))

    def test_all_models_forward_and_ctc_backward(self):
        x_sc = torch.rand(2, 3, 192, 256)
        gt_c = torch.rand(2, 4, 2)

        c_fc, _ = PlateCornerFC()(x_sc)
        self.assertEqual(c_fc.shape, (2, 4, 2))

        m_dsnt = PlateCornerDSNT()
        c_d, hm_d = m_dsnt(x_sc)
        self.assertEqual(c_d.shape, (2, 4, 2))
        self.assertEqual(hm_d.shape, (2, 4, 48, 64))
        plate_dsnt_loss(c_d, hm_d, gt_c).backward()

        x_pl = torch.rand(2, 3, 48, 160)
        targets = torch.tensor(encode_plate_text("鄂A8K629") + encode_plate_text("粤BD19285"), dtype=torch.long)
        target_lens = torch.tensor([7, 8], dtype=torch.long)
        input_lens = torch.tensor([40, 40], dtype=torch.long)
        ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

        for rec in (CRNNBiGRU(), LPRNetLite(), LPRNetSE()):
            logits = rec(x_pl)
            self.assertEqual(logits.shape, (40, 2, NUM_CLASSES))
            loss = ctc(torch.log_softmax(logits, dim=-1), targets, input_lens, target_lens)
            loss.backward()


if __name__ == "__main__":
    unittest.main()
