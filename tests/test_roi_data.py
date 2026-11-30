import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from data import MEAN, STD
from roi_data import RoiTrainDataset


class RoiTests(unittest.TestCase):
    def test_strict_and_auxiliary_share_crop_and_first_channel(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for kind in ("images", "gt"):
                (root / kind / "bird").mkdir(parents=True)
            labels = np.zeros((50, 60), dtype=np.uint8)
            labels[9:29, 12:32] = 204
            labels[13:25, 16:28] = 255
            aux, strict = labels > 127, labels == 255
            image = np.stack((strict, np.zeros_like(aux), aux), -1).astype(np.uint8) * 255
            mask = np.stack((labels, np.full_like(labels, 255), np.zeros_like(labels)), axis=-1)
            Image.fromarray(image).save(root / "images/bird/a.png")
            Image.fromarray(mask).save(root / "gt/bird/a.png")
            val = RoiTrainDataset(root / "images", root / "gt", 21, augment=False)[0]
            rgb = val["image"].numpy() * STD[:, None, None] + MEAN[:, None, None]
            np.testing.assert_array_equal(rgb[0] > 0.5, val["mask"][0].numpy())
            np.testing.assert_array_equal(rgb[2] > 0.5, val["auxiliary_mask"][0].numpy())
            self.assertEqual(int(val["mask"].sum()), 144)
            self.assertEqual(int(val["auxiliary_mask"].sum()), 400)
            self.assertEqual(val["orig_size"], (50, 60))
            train = RoiTrainDataset(root / "images", root / "gt", 32)
            state = random.getstate()
            try:
                random.seed(17)
                a = train[0]
                random.seed(17)
                b = train[0]
            finally:
                random.setstate(state)
            for name in ("image", "mask", "auxiliary_mask"):
                self.assertTrue(torch.equal(a[name], b[name]))
            self.assertTrue(torch.all(a["mask"] <= a["auxiliary_mask"]))
