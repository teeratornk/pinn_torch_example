from typing import Type

import torch
from torch import nn


class PINN(nn.Module):
    """
    Physics-Informed Neural Network (PINN) implementation.
    Simple fully-connected MLP.
    """

    def __init__(
        self,
        in_dim: int = 3,
        width: int = 64,
        depth: int = 6,
        activation: Type[nn.Module] = nn.Tanh,
    ):
        """
        Args:
            in_dim: Input dimension (e.g., 3 for t,x,y; 2 for x,y).
            width: Number of neurons per hidden layer.
            depth: Total number of layers (including input and output).
            activation: Activation function class.
        """
        super().__init__()
        layers = []
        layers.append(nn.Linear(in_dim, width))  # input layer
        layers.append(activation())
        for _ in range(depth - 2):  # hidden layers
            layers.append(nn.Linear(width, width))
            layers.append(activation())
        layers.append(nn.Linear(width, 1))  # output scalar u
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
