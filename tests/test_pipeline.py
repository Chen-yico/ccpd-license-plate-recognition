import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from lpr.ccpd import parse_ccpd_name
from lpr.charcnn import PlateOCR
from lpr.hog_detector import _descriptor
from lpr.metrics import ScoreBag, iou_box
from lpr.plate_cnn import BLANK, PlateCNN, combine_logits
from lpr.province import refine
from lpr.yellow import color_warp, yellow_box
from lpr.vision import needs_enhancement, plate_variants


class PipelineTests(unittest.TestCase):
    def test_balanced_voting_is_per_view(self):
        old = torch.zeros(2,8,BLANK+1)
        new = old.clone()
        old[0,:,2] = 12
        new[1,:,3] = 12
        out = combine_logits(old,new)
        self.assertTrue((out[0,:,2]>9).all())
        self.assertTrue((out[1,:,3]>9).all())
        self.assertTrue(torch.allclose(combine_logits(old,old),old))

    def test_yellow_color_and_warp(self):
        im = np.zeros((100,240,3),np.uint8)
        cv2.fillConvexPoly(im,np.int32([[20,35],[216,15],[190,67],[18,88]]),(0,185,230))
        box = (18,15,216,88)
        self.assertTrue(yellow_box(im,box))
        self.assertEqual(color_warp(im,box).shape,(48,160,3))
        self.assertFalse(yellow_box(im[:,:,::-1],box))
        self.assertIsNone(color_warp(np.zeros_like(im),box))

    def test_province_correction_only_changes_first_character(self):
        net = Mock(return_value=torch.eye(31)[9:10]*15)
        p = torch.zeros(7,65)
        p[:,0] = 1
        self.assertEqual(refine(net,torch.zeros(1),p)[0].argmax(),0)
        net.assert_not_called()
        p[0,:2] = .5
        result = refine(net,torch.zeros(1),p)
        self.assertEqual(result[0].argmax(),9)
        self.assertTrue((result[1:,0]==1).all())

    def test_plate_cnn_dark_input(self):
        with torch.inference_mode():
            logits = PlateCNN().eval()(torch.zeros(2, 1, 48, 160))
        self.assertEqual(logits.shape, (2, 8, BLANK + 1))
        self.assertTrue(torch.isfinite(logits).all())

    def test_ccpd_label(self):
        row = parse_ccpd_name("01-1_2-10,10_100,50-100,50_10,50_10,10_100,10-0_0_1_2_3_4_5-10-10_ccpd_blur_0001.jpg")
        self.assertEqual(row["text"], "皖ABCDEF")
        self.assertEqual(row["subset"], "ccpd_blur")

    def test_threshold_and_extra_detection(self):
        gt = [0, 0, 100, 50]
        pred = [0, 0, 50, 50]
        self.assertEqual(iou_box(gt, pred), 0.5)
        bag = ScoreBag()
        bag.add(gt, "皖ABCDEF", [{"bbox": pred, "text": "皖ABCDEF"}] * 2, 1, 1, 0)
        self.assertEqual(bag.summary()["detection"]["precision"], 0.5)
        self.assertEqual(bag.summary()["end2end"]["accuracy"], 1)

    def test_hog_available(self):
        self.assertEqual(_descriptor().getDescriptorSize(), 3780)

    def test_dark_input_preserved_and_lifted(self):
        plate = np.full((70, 220, 3), 20, np.uint8)
        plate[:, 80:140] = 55
        source = plate.copy()
        self.assertTrue(needs_enhancement(plate))
        enhanced = list(plate_variants(plate))[2]
        np.testing.assert_array_equal(plate, source)
        self.assertEqual(enhanced.shape, plate.shape[:2])
        self.assertGreater(enhanced.mean(), plate.mean())

    def test_sharp_image_unchanged_and_blur_sharpened(self):
        plate = np.full((70, 220, 3), 180, np.uint8)
        plate[:, ::12] = 0
        self.assertFalse(needs_enhancement(plate))
        blurry = cv2.GaussianBlur(plate, (0, 0), 2.0)
        self.assertTrue(needs_enhancement(blurry))
        self.assertGreater(list(plate_variants(blurry))[3].std(), blurry.std())

    def test_vote_weights_and_length(self):
        ocr = PlateOCR.__new__(PlateOCR)
        ocr.chars = ["a", "b"]
        ocr._read_crop = Mock(side_effect=[("皖ABCDEF", 0.8), ("皖ABCDEG", 0.4), ("皖ABCDEG1", 0.6)])
        ocr._probabilities = Mock(side_effect=[
            torch.tensor([1., 0.]).repeat(56, 1), torch.tensor([0., 1.]).repeat(56, 1)])
        ocr._decode = lambda x: x
        dark = np.full((70, 220, 3), 30, np.uint8)
        result = ocr._read_views([dark] * 3, enhance=True)
        self.assertEqual(tuple(result.shape), (7, 2))
        self.assertAlmostEqual(float(result[0, 0]), 16 / 17)

    @patch("lpr.charcnn.plate_variants")
    def test_skip_confident_or_disabled(self, enhance):
        ocr = PlateOCR.__new__(PlateOCR)
        ocr._read_crop = Mock(side_effect=[("皖ABCDEF", 0.99), ("皖ABCDEG", 0.5)])
        dark = np.full((70, 220, 3), 30, np.uint8)
        ocr._read_views([dark], enhance=True)
        ocr._read_views([dark], enhance=False)
        enhance.assert_not_called()


if __name__ == "__main__":
    unittest.main()
