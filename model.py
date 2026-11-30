"""U-Net with an ImageNet ResNet-18 encoder and a trainable skip decoder."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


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

    def forward(self, image):
        encoder = self.encoder
        x2 = encoder.relu(encoder.bn1(encoder.conv1(image)))
        x4 = encoder.layer1(encoder.maxpool(x2))
        x8 = encoder.layer2(x4)
        x16 = encoder.layer3(x8)
        x32 = encoder.layer4(x16)
        x = self.up16(self.center(x32), x16)
        x = self.up8(x, x8)
        x = self.up4(x, x4)
        x = self.up2(x, x2)
        return F.interpolate(self.head(x), size=image.shape[-2:],
                             mode="bilinear", align_corners=False)
