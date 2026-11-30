import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision import models
from torchvision.models.resnet import BasicBlock


ENCODERS = {
    'resnet18': (models.resnet18, models.ResNet18_Weights.DEFAULT),
    'resnet34': (models.resnet34, models.ResNet34_Weights.DEFAULT),
    'efficientnet_b3': (models.efficientnet_b3, models.EfficientNet_B3_Weights.DEFAULT),
}


def conv_block(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.reduce = conv_block(in_channels, out_channels, 1)
        self.skip = conv_block(skip_channels, out_channels, 1)
        self.refine = nn.Sequential(conv_block(2 * out_channels, out_channels), conv_block(out_channels, out_channels))

    def forward(self, x, skip):
        x = F.interpolate(self.reduce(x), size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.refine(torch.cat((x, self.skip(skip)), dim=1))


def build_encoder(name, pretrained):
    factory, weights = ENCODERS[name]
    backbone = factory(weights=weights if pretrained else None)
    if name == 'efficientnet_b3':
        features = backbone.features
        stages = [features[:2], features[2], features[3], features[4:6], features[6:8]]
        return nn.ModuleList(stages), (24, 32, 48, 136, 384)
    stages = [nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu), nn.Sequential(backbone.maxpool, backbone.layer1), backbone.layer2, backbone.layer3, backbone.layer4]
    return nn.ModuleList(stages), (64, 64, 128, 256, 512)


class UNet(nn.Module):
    def __init__(self, encoder, decoder_channels, pretrained=False):
        super().__init__()
        self.encoder, encoder_channels = build_encoder(encoder, pretrained)
        self.decoder = nn.ModuleList(
            DecoderBlock(in_channels, skip_channels, out_channels)
            for in_channels, skip_channels, out_channels in zip(
                (encoder_channels[-1], *decoder_channels[:-1]), reversed(encoder_channels[:-1]), decoder_channels, strict=True
            )
        )
        self.head = nn.Conv2d(decoder_channels[-1], 1, kernel_size=1)

    def forward(self, x):
        size = x.shape[-2:]
        skips = []
        for stage in self.encoder:
            x = stage(x)
            skips.append(x)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = block(x, skip)
        return F.interpolate(self.head(x), size=size, mode='bilinear', align_corners=False)[:, 0]


def fuse_batch_norm(model):
    for module in model.modules():
        if isinstance(module, nn.Sequential):
            for index in range(len(module) - 1):
                conv, norm = module[index], module[index + 1]
                if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                    module[index] = fuse_conv_bn_eval(conv, norm)
                    module[index + 1] = nn.Identity()
        if isinstance(module, BasicBlock):
            module.conv1 = fuse_conv_bn_eval(module.conv1, module.bn1)
            module.conv2 = fuse_conv_bn_eval(module.conv2, module.bn2)
            module.bn1 = nn.Identity()
            module.bn2 = nn.Identity()
