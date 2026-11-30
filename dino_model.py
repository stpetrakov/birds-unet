"""ResNet U-Net with frozen, ImageNet-1k DINOv1 ViT-S/8 patch features."""
import hashlib
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch import nn

from model import UNet


DINO_MODEL = "vit_small_patch8_224.dino"
DINO_REVISION = "35030b73013bb9fcbf66a5b542b96a7e2fd9ec9e"
DINO_SHA256 = "e1b79616ce6d1b8dc3cc0d5952b6d0958356a189122882493e665d28f20654a0"
DINO_URL = f"https://huggingface.co/timm/{DINO_MODEL}/resolve/{DINO_REVISION}/model.safetensors"


def dino_encoder(pretrained, dynamic=False):
    overlay = {}
    if pretrained:
        cache = Path(torch.hub.get_dir()) / "checkpoints"
        cache.mkdir(parents=True, exist_ok=True)
        weights = cache / f"timm-dino-vits8-{DINO_SHA256[:8]}.safetensors"
        if not weights.exists():
            torch.hub.download_url_to_file(DINO_URL, str(weights), hash_prefix=DINO_SHA256)
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DINO_SHA256:
                raise ValueError(f"DINO checkpoint hash mismatch: {weights}")
        overlay["file"] = str(weights)
    return timm.create_model(DINO_MODEL, num_classes=0, pretrained=pretrained,
                             pretrained_cfg_overlay=overlay, dynamic_img_size=dynamic).requires_grad_(False).eval()


class DinoUNet(UNet):
    def __init__(self, config, pretrained=False):
        super().__init__(pretrained=pretrained)
        self.dino_size = config.get("dino_size", 224)
        if self.dino_size < 8 or self.dino_size % 8:
            raise ValueError("dino_size must be a positive multiple of patch size 8")
        self.dino = dino_encoder(pretrained, dynamic=self.dino_size != 224)
        self.dino_amp = config.get("dino_amp", True)
        self.to_skip8 = nn.Conv2d(384, 128, 1, bias=False)
        self.to_skip16 = nn.Conv2d(384, 256, 1, bias=False)
        nn.init.zeros_(self.to_skip8.weight)
        nn.init.zeros_(self.to_skip16.weight)
        self.aux_head = nn.Conv2d(12, len(config["aux_levels"]), 1)

    def load_parent_weights(self, parent_state):
        """Restore a complete DINO parent or extend a trained ResNet U-Net."""
        if "dino.pos_embed" in parent_state:
            self.load_state_dict(parent_state, strict=True)
            return
        prefixes = ("dino.", "to_skip8.", "to_skip16.", "aux_head.")
        additions = {k for k in self.state_dict() if k.startswith(prefixes)}
        missing, extra = self.load_state_dict(parent_state, strict=False)
        if set(missing) != additions or extra:
            raise ValueError("Expected complete base ResNet U-Net weights for DINO warm start")
        self.dino = dino_encoder(pretrained=True, dynamic=self.dino_size != 224)
        with torch.no_grad():
            self.aux_head.weight.copy_(self.head.weight.expand_as(self.aux_head.weight))
            self.aux_head.bias.copy_(self.head.bias.expand_as(self.aux_head.bias))

    def train(self, mode=True):
        super().train(mode)
        self.dino.eval()
        return self

    @torch.no_grad()
    def patch_map(self, image):
        # Both encoders use the same normalized RGB input, including random crops
        # and flips. Interpolation keeps the feature maps aligned with both skips.
        rgb = F.interpolate(image, (self.dino_size, self.dino_size), mode="bilinear", align_corners=False)
        use_amp = self.dino_amp and image.device.type in ("cuda", "mps")
        with torch.autocast(image.device.type, dtype=torch.float16, enabled=use_amp):
            tokens = self.dino.forward_features(rgb)[:, self.dino.num_prefix_tokens:]
        side = self.dino_size // 8
        return tokens.transpose(1, 2).reshape(len(image), 384, side, side)

    def decoded_features(self, image):
        encoder = self.encoder
        x2 = encoder.relu(encoder.bn1(encoder.conv1(image)))
        x4 = encoder.layer1(encoder.maxpool(x2))
        x8 = encoder.layer2(x4)
        x16 = encoder.layer3(x8)
        x32 = encoder.layer4(x16)
        semantic = self.patch_map(image).to(x8.dtype)
        s16 = F.interpolate(self.to_skip16(semantic), x16.shape[-2:],
                            mode="bilinear", align_corners=False)
        s8 = F.interpolate(self.to_skip8(semantic), x8.shape[-2:],
                           mode="bilinear", align_corners=False)
        x = self.up16(self.center(x32), x16 + s16)
        x = self.up8(x, x8 + s8)
        x = self.up4(x, x4)
        return self.up2(x, x2)

    def forward_training(self, image):
        x = self.decoded_features(image)
        # Main and auxiliary supervision share one forward pass through both encoders.
        logits = torch.cat((self.head(x), self.aux_head(x)), dim=1)
        logits = F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return logits[:, :1], logits[:, 1:]
