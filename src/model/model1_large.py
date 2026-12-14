"""
model1_large.py - Model 1 Large: the same detector as model1.py with a larger network.

Same 104 x 104 output grid, labels, loss, decoding and training as Model 1, so a change in
score comes from the network. What is different:
  1. One more encoder level, 512 x 13 x 13 (stride 32). Each output cell can now use a
     455 px wide area, more than the 416 px image, instead of 167 px (both measured).
  2. A residual block at the 104, 52 and 26 levels, so features are refined more before shrinking.
  3. One more upsampling block, 13 -> 26, to bring the wide view back to the fine grid.

                                                                       parameters
  Model 1        416 > 208 > 104 > 52 > 26      > 52 > 104 > head      1.9 M
  Model 1 Large  416 > 208 > 104 > 52 > 26 > 13 > 26 > 52 > 104 > head 9.4 M

Trained from scratch on synthetic images only, like the other models.
"""
import torch.nn as nn
import torch.nn.functional as F

from model1 import Model1, UpBlock
from shared import DownBlock, conv_bn_relu


class ResBlock(nn.Module):
    """Two convs whose result is added to the input. The shortcut makes a deeper network easier to train."""

    def __init__(self, c):
        super().__init__()
        self.conv1 = conv_bn_relu(c, c)
        self.conv2 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.conv2(self.conv1(x)))


class EncoderLarge(nn.Module):
    """The shared Encoder plus residual blocks and a stride-32 level."""

    def __init__(self):
        super().__init__()
        self.stem = conv_bn_relu(3, 32, stride=2)                          # 32 x 208 x 208, stride 2
        self.down1 = nn.Sequential(DownBlock(32, 64), ResBlock(64))        # 64 x 104 x 104, stride 4
        self.down2 = nn.Sequential(DownBlock(64, 128), ResBlock(128))      # 128 x 52 x 52,  stride 8
        self.down3 = nn.Sequential(DownBlock(128, 256), ResBlock(256))     # 256 x 26 x 26,  stride 16
        self.down4 = DownBlock(256, 512)                                   # 512 x 13 x 13,  stride 32

    def forward(self, x):
        f1 = self.down1(self.stem(x))
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        return f1, f2, f3, self.down4(f3)


class Model1Large(Model1):
    """targets, loss and decode, and the layers up1, up2 and head, come from Model1."""

    def __init__(self, **cfg):
        super().__init__(**cfg)
        self.encoder = EncoderLarge()                 # replaces the small encoder
        self.up0 = UpBlock(512, 256, 256)             # 256 x 26 x 26

    def forward(self, x):
        f1, f2, f3, f4 = self.encoder(x)
        d = self.up0(f4, f3)
        d = self.up1(d, f2)
        d = self.up2(d, f1)
        return self.head(d)
