"""Coarse-to-fine U-Net: localize in the whole image, refine at higher detail."""
from torch import nn
import torch
import torch.nn.functional as F

from model import UNet, build_model, conv_bn_relu
from roi import boxes_from_logits, crop_tensor, paste_logits


class LocalUNet(UNet):
    """Refine the strict mask at full crop resolution; use majority supervision in training."""

    def __init__(self):
        super().__init__(pretrained=False)
        self.auxiliary_head = nn.Conv2d(12, 1, 1)
        self.boundary_features = nn.Conv2d(12, 6, 1)
        self.boundary_head = nn.Sequential(
            conv_bn_relu(9, 12, 3), conv_bn_relu(12, 12, 3), nn.Conv2d(12, 1, 1),
        )
        nn.init.zeros_(self.boundary_head[-1].weight)
        nn.init.zeros_(self.boundary_head[-1].bias)

    def decode_outputs(self, image, auxiliary=False):
        features = self.decoded_features(image)
        size = image.shape[-2:]
        def up(value):
            return F.interpolate(value, size=size, mode="bilinear", align_corners=False)
        edge = self.boundary_head(torch.cat((image, up(self.boundary_features(features))), dim=1))
        logits = up(self.head(features)) + edge
        if auxiliary:
            return logits, up(self.auxiliary_head(features))
        return logits

    def forward(self, image):
        return self.decode_outputs(image)


class ZoomUNet(nn.Module):
    """Use only the input tensor to choose a crop and return a full-frame logit map."""

    def __init__(self, config):
        super().__init__()
        self.coarse = build_model({"encoder": config.get("coarse_encoder", "resnet18")})
        self.local = LocalUNet()
        self.coarse_size = config["coarse_size"]
        self.local_size = config["local_size"]
        self.scale = config["crop_scale"]
        self.blend = config["local_weight"]
        self.flip = config["flip"]

    def logits_with_flip(self, net, image):
        logits = net(image)
        if self.flip:
            logits = (logits + net(image.flip((-1,))).flip((-1,))) * 0.5
        return logits

    def locate(self, image):
        small = F.interpolate(image, (self.coarse_size, self.coarse_size),
                              mode="bilinear", align_corners=False)
        coarse = self.logits_with_flip(self.coarse, small)
        boxes = boxes_from_logits(coarse, scale=self.scale)
        return coarse, boxes, crop_tensor(image, boxes, self.local_size)

    def refine(self, coarse, boxes, local_input, output_size):
        local = self.logits_with_flip(self.local, local_input)
        return paste_logits(coarse, local, boxes, output_size, weight=self.blend)

    def forward(self, image):
        coarse, boxes, local_input = self.locate(image)
        return self.refine(coarse, boxes, local_input, image.shape[-2:])
