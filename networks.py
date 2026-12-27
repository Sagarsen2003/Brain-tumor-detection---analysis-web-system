"""Shallow and deep multi-task convolutional networks for a single MRI slice."""
import torch
from torch import nn
import torch.nn.functional as F


def block(inputs, outputs, depth, stride=1):
    layers = []
    for i in range(depth):
        layers.extend([nn.Conv2d(inputs if i == 0 else outputs, outputs, 3,
                                 stride if i == 0 else 1, 1, bias=False),
                       nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)])
    return nn.Sequential(*layers)


class ScanNet(nn.Module):
    def __init__(self, deep):
        super().__init__()
        depth = 2 if deep else 1
        a, b, c, d, e = (16, 32, 64, 96, 160) if deep else (12, 24, 40, 64, 96)
        self.stem = block(1, a, depth, stride=2)
        self.enc2 = block(a, b, depth, 2)
        self.enc3 = block(b, c, depth, 2)
        self.enc4 = block(c, d, depth, 2)
        self.bottleneck = block(d, e, depth, 2)
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(e, 4))
        self.dec4 = block(e + d, d, depth)
        self.dec3 = block(d + c, c, depth)
        self.dec2 = block(c + b, b, depth)
        self.dec1 = block(b + a, a, depth)
        self.mask = nn.Conv2d(a, 1, 1)

    @staticmethod
    def skip(x, prev):
        return torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), prev), 1)

    def forward(self, x):
        a = self.stem(x)
        b = self.enc2(a)
        c = self.enc3(b)
        d = self.enc4(c)
        e = self.bottleneck(d)
        feature = e.mean((2, 3))
        logits = self.classifier(feature)
        z = self.dec4(self.skip(e, d))
        z = self.dec3(self.skip(z, c))
        z = self.dec2(self.skip(z, b))
        z = self.dec1(self.skip(z, a))
        mask = F.interpolate(self.mask(z), scale_factor=2, mode="bilinear", align_corners=False)
        return logits, mask, feature


def objective(outputs, labels, masks):
    logits, seg, _ = outputs
    p = seg.sigmoid()
    dims = (1, 2, 3)
    dice = (2 * (p * masks).sum(dims) + 1) / ((p + masks).sum(dims) + 1)
    bce = F.binary_cross_entropy_with_logits(seg, masks)
    return F.cross_entropy(logits, labels, label_smoothing=0.025) + 2 * (1 - dice.mean()) + 3 * bce
