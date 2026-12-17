import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .spatial_transformer import SpatialTransformer
from torch.special import logit
from torchsummary import summary
# from models.Spatial_transformer import SpatialTransformer
from torch.utils.tensorboard import SummaryWriter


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
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)


    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX //2, diffX - diffX //2,
                        diffY //2, diffY - diffY //2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.activation_f = nn.Sigmoid()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.conv(x)
        # return self.activation_f(x)
        return torch.sigmoid(x)
        # return F.softmax(x, dim=1)


class Decoder(nn.Module):
    def __init__(self, n_classes=1, bilinear=False):
        super(Decoder, self).__init__()
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.up1 = Up(256, 128)
        self.up2 = Up(128, 64)
        self.up3 = Up(64, 32)
        self.up4 = Up(32, 16)
        self.outc = OutConv(16, n_classes)

        self.emd = DoubleConv(in_channels=2, out_channels=32)
        # 256 + 32
        self.conv_emd = nn.Conv2d(in_channels=288, out_channels=256, kernel_size=3, padding=1)

        # self.up1_1 = Up(512, 256)
        # self.up2_1 = Up(256, 128)
        # self.up3_1 = Up(128, 64)
        # self.up4_1 = Up(64, 32)
        # self.outc_1 = OutConv(32, n_classes)


        # self.trf5 = SpatialTransformer(720 / 16, 720 / 16, in_ch=512, mid_ch=256, out_ch=256,
        #                                p_list=[[3, 1, 1], [3, 1, 1]])
        # self.conv5 = DoubleConv(512, 512)
        #
        # self.trf4 = SpatialTransformer(720 / 8, 720 / 8, in_ch=256, mid_ch=128, out_ch=128,
        #                                p_list=[[3, 1, 1], [3, 1, 1]])
        # self.trf3 = SpatialTransformer(720 / 4, 720 / 4, in_ch=128, mid_ch=64, out_ch=64, p_list=[[3, 1, 1], [3, 1, 1]])
        # self.trf2 = SpatialTransformer(720 / 2, 720 / 2, in_ch=64, mid_ch=32, out_ch=64, p_list=[[11, 0, 5], [7, 0, 3]])
        # self.trf1 = SpatialTransformer(720, 720, in_ch=32, mid_ch=16, out_ch=32, p_list=[[11, 0, 5], [7, 0, 3]])

        self.trf5 = SpatialTransformer(640 / 16, 640 / 16, in_ch=256, mid_ch=256, out_ch=256,
                                       p_list=[[3, 1, 1], [3, 1, 1]])
        self.trf4 = SpatialTransformer(640 / 8, 640 / 8, in_ch=128, mid_ch=128, out_ch=128,
                                       p_list=[[3, 1, 1], [3, 1, 1]])
        self.trf3 = SpatialTransformer(640 / 4, 640 / 4, in_ch=64, mid_ch=64, out_ch=64,
                                       p_list=[[3, 1, 1], [3, 1, 1]])
        self.trf2 = SpatialTransformer(640 / 2, 640 / 2, in_ch=32, mid_ch=32, out_ch=32,
                                       p_list=[[11, 0, 5], [7, 0, 3]])
        self.trf1 = SpatialTransformer(640, 640, in_ch=16, mid_ch=16, out_ch=16,
                                       p_list=[[11, 0, 5], [7, 0, 3]])
        self.conv5 = DoubleConv(256, 256)

    def forward(self, x0, x1, x2, x3, x4):
        t5 = self.conv5(self.trf5(x4))
        t4 = self.trf4(x3)
        t3 = self.trf3(x2)
        t2 = self.trf2(x1)
        t1 = self.trf1(x0)

        xd14 = self.up1(t5, t4)
        xd13 = self.up2(xd14, t3)
        xd12 = self.up3(xd13, t2)
        xd11 = self.up4(xd12, t1)

        xd1 = torch.sum(xd11, dim=0).unsqueeze(0)

        logits = self.outc(xd1).squeeze(0)


        # x5_1 = self.up1(x5, x4)
        # x4_1 = self.up2(x5_1, x3)
        # x3_1 = self.up3(x4_1, x2)
        # x2_1 = self.up4(x3_1, x1)
        # logits = self.outc(x2_1)

        # x5_ = self.trf5(x5)
        # x5_ = self.conv5(x5_)
        # skip_4 = self.trf4(x5_1)
        # x5_2 = self.up1_1(x5_, skip_4)
        # skip_3 = self.trf3(x4_1)
        # x4_2 = self.up2_1(x5_2, skip_3)
        # skip_2 = self.trf2(x3_1)
        # x3_2 = self.up3_1(x4_2, skip_2)
        # skip_1 = self.trf1(x2_1)
        # x2_2 = self.up4_1(x3_2, skip_1)
        # logits_1 = self.outc_1(x2_2)

        return logits


if __name__=='__main__':
    model = Decoder(n_classes=1)
    x5 = torch.tensor(np.zeros((512, 40, 40)))
    x4 = torch.tensor(np.zeros((256, 80, 80)))
    x3 = torch.tensor(np.zeros((128, 160, 160)))
    x2 = torch.tensor(np.zeros((64, 320, 320)))
    x1 = torch.tensor(np.zeros((32, 640, 640)))

    embedding = torch.tensor(np.zeros((5,2,1600)).astype(float))
    # input = input.astype(float)
    # print(type(input))
    # img = torch.tensor(input)
    # img = img.float()
    x5 = x5.float()
    x4 = x4.float()
    x3 = x3.float()
    x2 = x2.float()
    x1 = x1.float()

    if torch.cuda.is_available():
        model.cuda()
        # img = img.to('cuda')
        x5 = x5.to('cuda')
        x4 = x4.to('cuda')
        x3 = x3.to('cuda')
        x2 = x2.to('cuda')
        x1 = x1.to('cuda')

        embedding = embedding.to('cuda')

    output = model([x1, x2, x3, x4, x5], embedding)
    print(output.size())
    # print(model)

    # writer = SummaryWriter('logs/')
    # writer.add_graph(model, input_to_model=img)
    # writer.close()
    #
    # print(model)
    # summary(model, (3, 720, 720))