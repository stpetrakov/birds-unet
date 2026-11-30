import unittest

import torch

from roi import boxes_from_logits, crop_tensor, paste_logits


class RoiTests(unittest.TestCase):
    def test_empty_borders_and_positional_threshold(self):
        logits = torch.full((3, 1, 20, 40), -1.0)
        logits[1, 0, :2, 36:] = 0.0
        logits[2, 0, 10, 20] = 1.0
        boxes = boxes_from_logits(logits, 2)
        torch.testing.assert_close(boxes[0], torch.tensor([0., 0., 1., 1.]))
        torch.testing.assert_close(boxes[1], torch.tensor([.8, 0., 1., .2]))
        torch.testing.assert_close(boxes[2, 2:] - boxes[2, :2], torch.full((2,), .12))

    def test_full_frame_identity_and_half(self):
        box = torch.tensor([[0., 0., 1., 1.]])
        for dtype in (torch.float32, torch.float16):
            image = torch.arange(24, dtype=dtype).view(1, 1, 4, 6)
            crop = crop_tensor(image, box, (4, 6))
            self.assertEqual(crop.dtype, dtype)
            torch.testing.assert_close(crop, image, atol=1e-5, rtol=0)
            result = paste_logits(image, crop, box, (4, 6))
            torch.testing.assert_close(result, image, atol=1e-5, rtol=0)

    def test_pixel_aligned_crop_and_paste(self):
        source = torch.arange(32.0).reshape(1, 1, 4, 8)
        box = torch.tensor([[.25, .25, .75, .75]])
        crop = crop_tensor(source, box, (2, 4))
        torch.testing.assert_close(crop, source[:, :, 1:3, 2:6])
        baseline = torch.zeros_like(source)
        expected = baseline.clone()
        expected[:, :, 1:3, 2:6] = .65 * crop
        torch.testing.assert_close(paste_logits(baseline, crop, box, (4, 8)), expected)
        mask = crop_tensor((source > 16).float(), box, 11, mode="nearest")
        self.assertTrue(((mask == 0) | (mask == 1)).all())

    def test_batch_is_independent_and_local_differentiable(self):
        boxes = torch.tensor([[0., 0., .5, 1.], [.5, 0., 1., 1.]])
        local = torch.ones((2, 1, 2, 2), requires_grad=True)
        coarse = torch.zeros(2, 1, 2, 4)
        result = paste_logits(coarse, local, boxes, (2, 4), weight=1.)
        self.assertTrue((result[0, :, :, :2] == 1).all())
        self.assertTrue((result[0, :, :, 2:] == 0).all())
        torch.testing.assert_close(result[0].flip((-1,)), result[1])
        result.sum().backward()
        self.assertTrue((local.grad > 0).all())


if __name__ == "__main__":
    unittest.main()
