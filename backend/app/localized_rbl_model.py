"""Exact inference architecture recovered from the supplied RBL_recovery notebook. No training code."""

from torch import nn

import torch

class LocalDoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class LocalizedUNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.enc1 = LocalDoubleConv(1, 32)
        self.enc2 = LocalDoubleConv(32, 64)
        self.enc3 = LocalDoubleConv(64, 128)
        self.enc4 = LocalDoubleConv(128, 256)

        self.bottleneck = nn.Sequential(
            LocalDoubleConv(256, 512),
            nn.Dropout2d(0.2)
        )

        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec4 = LocalDoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = LocalDoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = LocalDoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = LocalDoubleConv(64, 32)

        self.output = nn.Conv2d(32, 3, 1)

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(
            torch.cat([self.up4(b), e4], dim=1)
        )

        d3 = self.dec3(
            torch.cat([self.up3(d4), e3], dim=1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return self.output(d1)
