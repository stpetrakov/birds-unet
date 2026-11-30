import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from roi import boxes_from_logits, crop_tensor, paste_logits

from multiview import MultiViewUNet


class Shift(nn.Module):
    def forward(self, image):
        return image[:, :1].roll(1, dims=-1)


class IdentityLogit(nn.Module):
    def forward(self, image):
        return image[:, :1]


class MultiViewTests(unittest.TestCase):
    def test_flip_weighted_mean(self):
        image = torch.arange(64.0).reshape(1, 1, 8, 8).repeat(1, 3, 1, 1)
        cfg = {"members": [{"config": {}, "size": 8, "weight": 1, "flip": True},
                           {"config": {}, "size": 8, "weight": 3}]}
        with patch("multiview.build_model", side_effect=[Shift(), IdentityLogit()]) as build:
            ensemble = MultiViewUNet(cfg)
        self.assertTrue(all(call.kwargs == {"pretrained": False} for call in build.call_args_list))
        logits = image[:, :1]
        flip = (logits.roll(1, dims=-1) + logits.roll(-1, dims=-1)) / 2
        torch.testing.assert_close(ensemble(image), (flip + 3 * logits) / 4)

    def test_single_member_full_roi_identity(self):
        image = torch.arange(1., 65.).reshape(1, 1, 8, 8).repeat(2, 3, 1, 1)
        cfg = {"members": [{"config": {}, "size": 8, "zoom_scale": 1.7}]}
        with patch("multiview.build_model", return_value=IdentityLogit()):
            ensemble = MultiViewUNet(cfg)
        torch.testing.assert_close(ensemble(image), image[:, :1])

    def test_single_scale_matches_legacy_on_nonsquare_canvas(self):
        image = torch.arange(5 * 9.0).reshape(1, 1, 5, 9).repeat(2, 3, 1, 1)
        spec = {"config": {}, "size": 8, "flip": True, "zoom_scale": 1.7}
        with patch("multiview.build_model", side_effect=[IdentityLogit(), IdentityLogit()]):
            legacy = MultiViewUNet({"members": [spec]})
            single = MultiViewUNet({"members": [dict(spec, global_scales=[8])]})
        self.assertTrue(torch.equal(legacy(image), single(image)))

    def test_multiscale_flip_and_single_local_view(self):
        torch.manual_seed(319)
        image = torch.randn(2, 3, 7, 11)
        spec = {"config": {}, "size": 8, "flip": True, "zoom_scale": 1.7, "global_scales": [5, 8, 12]}
        model = Shift()
        with patch("multiview.build_model", return_value=model) as build:
            ensemble = MultiViewUNet({"members": [spec]})
            build.assert_called_once()
        with patch.object(model, "forward", wraps=model.forward) as calls:
            actual = ensemble(image)
            self.assertEqual(calls.call_count, 2 * len(spec["global_scales"]) + 2)

        def manual(image):
            logits = image[:, :1]
            return (logits.roll(1, dims=-1) + logits.roll(-1, dims=-1)) / 2

        def resize(value, side):
            return F.interpolate(value, (side, side), mode="bilinear", align_corners=False)

        coarse = torch.stack([resize(manual(resize(image, s)), 8) for s in spec["global_scales"]]).mean(0)
        box = boxes_from_logits(coarse, 1.7)
        local = manual(crop_tensor(image, box, 8))
        torch.testing.assert_close(actual, paste_logits(coarse, local, box, image.shape[-2:], .5))

    def test_invalid_global_scales(self):
        for scales in [None, 8, [], [0], [8, 8], [False], [True], [8.2]]:
            with self.subTest(scales=scales), self.assertRaises(ValueError):
                MultiViewUNet({"members": [{"config": {}, "size": 8, "global_scales": scales}]})


if __name__ == "__main__":
    unittest.main()
