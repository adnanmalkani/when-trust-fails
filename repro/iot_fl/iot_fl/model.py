"""MLP d -> 64 -> 64 -> C with ReLU. No BatchNorm, no dropout.

Initialisation follows PyTorch's nn.Linear default (kaiming_uniform with a = sqrt(5), i.e. U(-1/sqrt(fan_in),
1/sqrt(fan_in)) for weights and biases), but is drawn from a seeded CPU generator so it is identical on every device.
"""
import math

import torch
from torch import nn


def make_mlp(d_in, n_classes, generator, hidden=(64, 64)):
    dims = [d_in, *hidden, n_classes]
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    model = nn.Sequential(*layers[:-1])
    with torch.no_grad():
        for m in model:
            if isinstance(m, nn.Linear):
                bound = 1.0 / math.sqrt(m.in_features)
                m.weight.copy_(torch.empty_like(m.weight).uniform_(-bound, bound, generator=generator))
                m.bias.copy_(torch.empty_like(m.bias).uniform_(-bound, bound, generator=generator))
    return model
