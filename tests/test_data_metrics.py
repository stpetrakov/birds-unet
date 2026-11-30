import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from data import BirdsDataset, collate_birds
from metrics import batch_ious, image_iou, restore_mask


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.images = Path(self.tmp.name) / "images"
        self.masks = Path(self.tmp.name) / "gt"

    def save(self, root, relative, data):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(data, dtype=np.uint8)).save(path)

    def test_channels_and_relative_pairing(self):
        # Same filename in two directories; mixed-case extensions.
        for category, size in [("wren", (4, 3)), ("tern", (2, 3))]:
            self.save(self.images, f"{category}/sample.v1.JPEG", np.full(size, 100))
            mask = np.zeros((*size, 3), dtype=np.uint8)
            mask[..., 1:] = 255
            mask[:, 0, 0] = 255
            mask[:, 1, 0] = 204
            self.save(self.masks, f"{category}/sample.v1.PNG", mask)
        dataset = BirdsDataset(self.images, self.masks, (6, 8), original_masks=True)
        batch = collate_birds([dataset[0], dataset[1]])
        self.assertEqual(batch["image"].shape, (2, 3, 6, 8))
        self.assertEqual(batch["image"].dtype, torch.float32)
        self.assertEqual(batch["mask"].shape, (2, 1, 6, 8))
        self.assertEqual(batch["orig_size"], [(2, 3), (4, 3)])
        self.assertEqual(batch["path"], ["tern/sample.v1.JPEG", "wren/sample.v1.JPEG"])
        np.testing.assert_allclose(
            batch["image"][0, :, 0, 0].numpy(),
            (100 / 255 - np.array([0.485, 0.456, 0.406])) / [0.229, 0.224, 0.225],
            atol=1e-6,
        )
        for truth in batch["original_mask"]:
            self.assertTrue(np.all(truth[:, 0] == 1))
            self.assertTrue(np.all(truth[:, 1:] == 0))
        self.assertEqual(set(torch.unique(batch["mask"]).tolist()), {0.0, 1.0})

    def test_without_mask_directory(self):
        self.save(self.images, "finch/a.png", np.zeros((4, 7)))
        sample = BirdsDataset(self.images, None, 8)[0]
        self.assertEqual(sample["orig_size"], (4, 7))
        self.assertEqual(set(sample), {"path", "image", "orig_size"})
        self.assertEqual(sample["image"].shape, (3, 8, 8))

    def test_conflicts_and_missing_masks(self):
        self.save(self.images, "tern/a.jpg", [[0, 0]])
        self.save(self.images, "tern/a.png", [[0, 0]])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            BirdsDataset(self.images, None, 8)
        (self.images / "tern/a.png").unlink()
        self.masks.mkdir()
        with self.assertRaisesRegex(ValueError, "missing masks"):
            BirdsDataset(self.images, self.masks, 8)


class IoUTests(unittest.TestCase):
    def test_image_weight_and_empty_rules(self):
        logits = torch.tensor([[[[-1.0]]], [[[1.0]]], [[[1.0]]]])
        masks = [np.zeros((2, 3)), np.zeros((5, 7)), np.array([[0, 1]])]
        self.assertEqual(batch_ious(logits, masks), [1.0, 0.0, 0.5])
        self.assertEqual(np.mean(batch_ious(logits, masks)), 0.5)
        self.assertEqual(image_iou(np.array([[0]]), np.array([[1]])), 0.0)

    def test_restore_logits_before_threshold(self):
        mask = restore_mask(np.array([[-3, 1]], dtype=np.float32), (1, 8))
        np.testing.assert_array_equal(mask, [[0, 0, 0, 0, 0, 1, 1, 1]])
        np.testing.assert_array_equal(restore_mask(np.zeros((1, 1)), (2, 3), 0.7), np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            restore_mask(np.ones((2, 2)), (2, 2), 1.0)


if __name__ == "__main__":
    unittest.main()
