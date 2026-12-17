import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),
            # nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
            # nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=False):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)


    def forward(self, x1):
        x1 = self.up(x1)
        return self.conv(x1)


class PFN(nn.Module):
    def __init__(self, prompt_channel=2):
        super(PFN, self).__init__()
        self.emd4 = DoubleConv(in_channels=prompt_channel, out_channels=64)
        self.emd3 = Up(64, 32)
        self.emd2 = Up(32, 16)
        self.emd1 = Up(16, 8)
        self.emd0 = Up(8, 4)

        self.conv4 = DoubleConv(320, 256)
        self.conv3 = DoubleConv(160, 128)
        self.conv2 = DoubleConv(80, 64)
        self.conv1 = DoubleConv(40, 32)
        self.conv0 = DoubleConv(20, 16)

    def forward(self, ex0, ex1, ex2, ex3, ex4, sparse_embeddings):
        x4 = torch.repeat_interleave(ex4.unsqueeze(0), sparse_embeddings.shape[0], dim=0)
        x3 = torch.repeat_interleave(ex3.unsqueeze(0), sparse_embeddings.shape[0], dim=0)
        x2 = torch.repeat_interleave(ex2.unsqueeze(0), sparse_embeddings.shape[0], dim=0)
        x1 = torch.repeat_interleave(ex1.unsqueeze(0), sparse_embeddings.shape[0], dim=0)
        x0 = torch.repeat_interleave(ex0.unsqueeze(0), sparse_embeddings.shape[0], dim=0)

        sparse_embd = sparse_embeddings.view(-1, 2, 40, 40).float()

        c4 = self.emd4(sparse_embd)
        cx4 = self.conv4(torch.cat([x4, c4], dim=1))

        c3 = self.emd3(c4)
        cx3 = self.conv3(torch.cat([x3, c3], dim=1))

        c2 = self.emd2(c3)
        cx2 = self.conv2(torch.cat([x2, c2], dim=1))

        c1 = self.emd1(c2)
        cx1 = self.conv1(torch.cat([x1, c1], dim=1))

        c0 = self.emd0(c1)
        cx0 = self.conv0(torch.cat([x0, c0], dim=1))

        return cx0, cx1, cx2, cx3, cx4

