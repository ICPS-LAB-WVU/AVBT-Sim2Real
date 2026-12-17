import numpy as np
import torch
from torch import nn

from typing import Any, Optional, Tuple, Type
from torchsummary import summary
from numpy import random


class PromptEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        input_image_size: Tuple[int, int],
        activation: Type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        # self.image_embedding_size = image_embedding_size
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)

        self.num_point_embeddings: int = 4  # pos/neg point + 2 box corners
        point_embeddings = [nn.Embedding(1, embed_dim) for i in range(self.num_point_embeddings)]
        self.point_embeddings = nn.ModuleList(point_embeddings)
        self.not_a_point_embed = nn.Embedding(1, embed_dim)


    def _embed_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        boxes = boxes + 0.5
        # print(boxes.size())
        coords = boxes.reshape(-1, 2, 2)
        # print("coords:", coords.size())
        corner_embedding = self.pe_layer.forward_with_coords(coords, self.input_image_size)
        corner_embedding[:, 0, :] += self.point_embeddings[2].weight
        corner_embedding[:, 1, :] += self.point_embeddings[3].weight

        # print(corner_embedding.size())
        # corner_embedding = corner_embedding.reshape(boxes.shape[0], boxes.shape[1], 2, self.embed_dim)
        return corner_embedding

    def _get_batch_size(
        self,
        boxes: Optional[torch.Tensor],
    ) -> int:
        if boxes is not None:
            return boxes.shape[0]
        else:
            return 1

    def _get_device(self) -> torch.device:
        return self.point_embeddings[0].weight.device

    def forward(
        self,
        boxes: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        bs = self._get_batch_size(boxes)
        if boxes is not None:
            box_embeddings = self._embed_boxes(boxes)
        return box_embeddings


class PositionEmbeddingRandom(nn.Module):

    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        h, w = size
        device: Any = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w

        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.permute(2, 0, 1)  # C x H x W

    def forward_with_coords(
        self, coords_input: torch.Tensor, image_size: Tuple[int, int]
    ) -> torch.Tensor:
        coords = coords_input.clone()
        coords[:, :, 0] = coords[:, :, 0] / image_size[1]
        coords[:, :, 1] = coords[:, :, 1] / image_size[0]
        return self._pe_encoding(coords.to(torch.float))  # B x N x C


if __name__=="__main__":
    model = PromptEncoder(256, (640, 640))

    if torch.cuda.is_available():
        model.cuda()

    input = random.rand(8,1,4)
    input = input.astype(float)
    print(type(input))
    img = torch.tensor(input)
    img = img.float()

    if torch.cuda.is_available():
        model.cuda()
        img = img.to('cuda')

    output = model(img)
    print("hello")
    print(output.size())
    # # print(output[4].shape)
    # # exit()
    #
    # summary(model,(1,4))

