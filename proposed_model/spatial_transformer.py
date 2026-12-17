import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torchsummary import summary
from torch.utils.tensorboard import SummaryWriter


class SpatialTransformer(nn.Module):
    def __init__(self, input_size, output_size, in_ch=3, mid_ch=8, out_ch=16, p_list=[[11, 0, 5], [7, 0, 3]]):
        super(SpatialTransformer, self).__init__()

        self.input_size = input_size
        self.output_size = output_size
        self.in_ch = in_ch
        self.mid_ch = mid_ch
        self.out_ch = out_ch
        k1,p1,s1 = p_list[0]
        k2,p2,s2 = p_list[1]

        self.localization = nn.Sequential(
            nn.Conv2d(self.in_ch, self.mid_ch, kernel_size=k1, stride=s1, padding=p1),
            nn.BatchNorm2d(self.mid_ch),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(self.mid_ch, self.out_ch, kernel_size=k2, stride=s2, padding=p2),
            nn.BatchNorm2d(self.out_ch),
            nn.ReLU(),
            nn.MaxPool2d(2)

        )

        self.neuron_num = output_shape(2, self.input_size, self.out_ch, p_list)
        self.fc_loc = nn.Sequential(
            nn.Linear(self.neuron_num, 32),
            nn.ReLU(),
            nn.Linear(32, 3 * 3)
        )

        self.fc_loc[-1].weight.data.fill_(0)
        self.fc_loc[-1].bias.data = torch.FloatTensor([1, 0, 0, 0, 1, 0, 0, 0, 1])

    def forward(self, x):
        theta = self.localization(x)
        theta = theta.view(-1, self.neuron_num)
        theta = self.fc_loc(theta)
        theta = theta.view(-1, 3, 3)
        # grid = F.affine_grid(theta, x.size())#torch.Size((x.size(0), self.in_ch, self.output_size, self.output_size)))
        grid = generate_homo_grid(theta, x.size())
        x = F.grid_sample(x, grid)

        return x


def output_shape(conv_num, ip_shape, channel, p_list):
    for i in range(conv_num):
        p = p_list[i]
        op_shape = int((((ip_shape-p[0]+2*p[1])/p[2])+1)/2)
        ip_shape = op_shape
    return (op_shape**2)*channel

def generate_homo_grid(homo, size):
    N, C, H, W = size

    base_grid = homo.new(N, H, W, 3)
    linear_points = torch.linspace(-1, 1, W) if W > 1 else torch.Tensor([-1])
    base_grid[:, :, :, 0] = torch.ger(torch.ones(H), linear_points).expand_as(base_grid[:, :, :, 0])
    linear_points = torch.linspace(-1, 1, H) if H > 1 else torch.Tensor([-1])
    base_grid[:, :, :, 1] = torch.ger(linear_points, torch.ones(W)).expand_as(base_grid[:, :, :, 1])
    base_grid[:, :, :, 2] = 1
    grid = torch.bmm(base_grid.view(N, H * W, 3), homo.transpose(1, 2))
    grid = grid.view(N, H, W, 3)
    grid_new = grid.clone()
    Divider = grid[:,:,:,2].clone()
    Divider[grid[:,:,:,2]==0]=0.0001
    grid_new[:, :, :, 0] = grid[:, :, :, 0] / Divider
    grid_new[:, :, :, 1] = grid[:, :, :, 1] / Divider
    grid_new = grid_new[:, :, :, :2].float()

    return grid_new

if __name__=='__main__':
    # ip_shape = 720
    # p_list = [[11, 0, 5], [7, 0, 3]]
    # # p_list = [[3, 1, 1], [3, 1, 1]]
    # conv_num = 2
    # channel=16
    # print(output_shape(conv_num, ip_shape, channel, p_list))
    # exit()
    model = SpatialTransformer(640, 640)
    input = np.zeros((1, 3, 640, 640))
    input = input.astype(float)
    print(type(input))
    img = torch.tensor(input)
    img = img.float()
    #
    if torch.cuda.is_available():
        model.cuda()
        img = img.to('cuda')
    #
    print(model)
    #
    writer = SummaryWriter('logs/')
    writer.add_graph(model, input_to_model=img)
    writer.close()

    print(model)
    summary(model, (3, 640, 640))