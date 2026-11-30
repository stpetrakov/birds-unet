"""Refine a trained ConvNeXt U-Net using a narrow full-resolution RGB branch."""
import torch
from torch import nn
import torch.nn.functional as F

from model import ConvNeXtUNet, conv_bn_relu


class ConvNeXtRefiner(ConvNeXtUNet):
    def __init__(self, config, pretrained=False):
        super().__init__(pretrained)
        self.compress = conv_bn_relu(16, 5, 1)
        self.boundary = nn.Sequential(
            conv_bn_relu(8, 8, 3),
            nn.Conv2d(8, 1, kernel_size=1),
        )
        nn.init.zeros_(self.boundary[-1].weight)
        nn.init.zeros_(self.boundary[-1].bias)
        self.aux_head = nn.Conv2d(16, len(config["aux_levels"]), kernel_size=1)

    def load_parent_weights(self, parent_state):
        if parent_state.keys() == self.state_dict().keys():
            self.load_state_dict(parent_state, strict=True)
            return
        new_layers = ("boundary.", "compress.", "aux_head.")
        expected = {key for key in self.state_dict() if not key.startswith(new_layers)}
        if set(parent_state) != expected:
            raise ValueError("Expected complete base ConvNeXt U-Net weights for refinement")
        self.load_state_dict(parent_state, strict=False)
        with torch.no_grad():
            self.aux_head.weight.copy_(self.head.weight.expand_as(self.aux_head.weight))
            self.aux_head.bias.copy_(self.head.bias.expand_as(self.aux_head.bias))

    def corrected_logits(self, image, include_aux):
        features = self.decoded_features(image)
        size = image.shape[-2:]
        coarse = self.head(features)
        if include_aux:
            coarse = torch.cat((coarse, self.aux_head(features)), dim=1)
        coarse = F.interpolate(coarse, size=size, mode="bilinear", align_corners=False)
        detail = F.interpolate(self.compress(features), size=size, mode="bilinear", align_corners=False)
        residual = self.boundary(torch.cat((detail, image), dim=1))
        return coarse + residual

    def forward(self, image):
        return self.corrected_logits(image, include_aux=False)

    def forward_training(self, image):
        logits = self.corrected_logits(image, include_aux=True)
        return logits[:, :1], logits[:, 1:]
