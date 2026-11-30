"""U-Net variants with ImageNet encoders and trainable skip decoders."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, ResNet18_Weights, convnext_tiny, resnet18


def conv_bn_relu(inputs, outputs, kernel):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    def __init__(self, inputs, skip_inputs, outputs):
        super().__init__()
        self.project = conv_bn_relu(skip_inputs, outputs, 1)
        self.fuse = nn.Sequential(
            conv_bn_relu(inputs + outputs, outputs, 3),
            conv_bn_relu(outputs, outputs, 3),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, self.project(skip)], dim=1))


class UNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = resnet18(weights=weights)
        self.encoder.fc = nn.Identity()
        self.center = conv_bn_relu(512, 96, 1)
        self.up16 = UpBlock(96, 256, 64)
        self.up8 = UpBlock(64, 128, 40)
        self.up4 = UpBlock(40, 64, 24)
        self.up2 = UpBlock(24, 64, 12)
        self.head = nn.Conv2d(12, 1, kernel_size=1)

    def decoded_features(self, image):
        encoder = self.encoder
        x2 = encoder.relu(encoder.bn1(encoder.conv1(image)))
        x4 = encoder.layer1(encoder.maxpool(x2))
        x8 = encoder.layer2(x4)
        x16 = encoder.layer3(x8)
        x32 = encoder.layer4(x16)
        x = self.up16(self.center(x32), x16)
        x = self.up8(x, x8)
        x = self.up4(x, x4)
        return self.up2(x, x2)

    def forward(self, image):
        x = self.decoded_features(image)
        return F.interpolate(self.head(x), size=image.shape[-2:],
                             mode="bilinear", align_corners=False)


class ConvNeXtUNet(nn.Module):
    """ConvNeXt starts at stride 4; learn a separate stride-2 skip from RGB."""

    def __init__(self, pretrained=False):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = convnext_tiny(weights=weights).features
        self.detail = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            conv_bn_relu(24, 24, 3),
        )
        self.center = conv_bn_relu(768, 160, 1)
        self.up16 = UpBlock(160, 384, 96)
        self.up8 = UpBlock(96, 192, 64)
        self.up4 = UpBlock(64, 96, 40)
        self.up2 = UpBlock(40, 24, 16)
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def decoded_features(self, image):
        stages = self.encoder
        x4 = stages[1](stages[0](image))
        x8 = stages[3](stages[2](x4))
        x16 = stages[5](stages[4](x8))
        x32 = stages[7](stages[6](x16))
        x = self.up16(self.center(x32), x16)
        x = self.up8(x, x8)
        x = self.up4(x, x4)
        return self.up2(x, self.detail(image))

    def forward(self, image):
        x = self.decoded_features(image)
        return F.interpolate(self.head(x), size=image.shape[-2:],
                             mode="bilinear", align_corners=False)


def build_model(config, pretrained=False):
    encoder = config.get("encoder", "resnet18")
    if encoder == "multiview":
        from multiview import MultiViewUNet
        return MultiViewUNet(config)
    if encoder == "dino_resnet18":
        from dino_model import DinoUNet
        return DinoUNet(config, pretrained=pretrained)
    if encoder == "zoom_resnet18":
        from zoom_model import ZoomUNet
        return ZoomUNet(config)
    if encoder == "convnext_refine":
        from convnext_refine import ConvNeXtRefiner
        return ConvNeXtRefiner(config, pretrained=pretrained)
    if encoder == "convnext_tiny":
        return ConvNeXtUNet(pretrained=pretrained)
    if encoder == "resnet18":
        return UNet(pretrained=pretrained)
    raise ValueError(f"Unknown model encoder: {encoder}")
