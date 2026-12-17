import torch
import torch.nn as nn
import numpy as np
from numpy import random

from torch.nn import functional as F

from .prompt_encoder import PromptEncoder
from .image_encoder import Encoder
from .prompt_fusion_network import PFN
from .emb_decoder import Decoder


class study4model(nn.Module):
    def __init__(self, image_encoder=Encoder, prompt_encoder=PromptEncoder, image_decoder=Decoder):
        super(study4model, self).__init__()
        self.image_encoder = image_encoder(3)
        self.prompt_encoder = prompt_encoder(1600, (640,640))
        self.image_decoder = image_decoder(1)
        self.pe_network = PFN(2)

    def forward(self, input_images, boxes):
        embd_x1, embd_x2, embd_x3, embd_x4, embd_x5 = self.image_encoder(input_images)

        outputs_list = []
        for i, (cur_box, cur_x1, cur_x2, cur_x3, cur_x4, cur_x5)  in enumerate(zip(boxes, embd_x1, embd_x2, embd_x3, embd_x4, embd_x5)):
            sparse_embeddings = self.prompt_encoder(cur_box)

            pcur_x1, pcur_x2, pcur_x3, pcur_x4, pcur_x5 = self.pe_network(cur_x1, cur_x2, cur_x3, cur_x4, cur_x5, sparse_embeddings)

            output = self.image_decoder(pcur_x1, pcur_x2, pcur_x3, pcur_x4, pcur_x5)
            outputs_list.append(output)

        # for i, (cur_box, embd_slices) in enumerate(zip(boxes, zip(*image_embeddings))):
        #     cur_embedding = [e_slices for e_slices in embd_slices]
        #     sparse_embeddings = self.prompt_encoder(cur_box)
        #     output = self.image_decoder(cur_embedding, sparse_embeddings)
        #     outputs.append(output)


        outputs = torch.stack(outputs_list, dim=0)
        return outputs


if __name__=="__main__":
    model = study4model()
    input = np.zeros((8, 3, 640, 640))
    img = torch.tensor(input)
    img = img.float()

    input = random.rand(8, 1, 4)
    print(type(input))
    boxes = torch.tensor(input)
    boxes = boxes.float()
    #
    if torch.cuda.is_available():
        model.cuda()
        img = img.to('cuda')
        boxes = boxes.to('cuda')
    #
    print(model)
    #
    # writer = SummaryWriter('logs/')
    # writer.add_graph(model, input_to_model=img)
    # writer.close()
    #
    # print(model)
    # summary(model, (3, 720, 720))