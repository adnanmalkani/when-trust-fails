"""CNN from paper Table II / test_byz_p.py:37-48, with MXNet-equivalent initialisation."""
import math

import torch
from torch import nn


def make_cnn(num_outputs=10):
    return nn.Sequential(
        nn.Conv2d(1, 30, 3), nn.ReLU(),       # gluon Conv2D(30, 3, relu)        :41
        nn.MaxPool2d(2, 2),                   # MaxPool2D(2, 2)                  :42
        nn.Conv2d(30, 50, 3), nn.ReLU(),      # Conv2D(50, 3, relu)              :43
        nn.MaxPool2d(2, 2),                   #                                  :44
        nn.Flatten(),                         #                                  :45
        nn.Linear(5 * 5 * 50, 100), nn.ReLU(),  # Dense(100, relu)               :46
        nn.Linear(100, num_outputs),          # Dense(10); softmax lives in the loss  :47
    )


def mxnet_xavier_init_(model, magnitude=2.24):
    """mx.init.Xavier(magnitude=2.24) (test_byz_p.py:200).

    MXNet defaults rnd_type='uniform', factor_type='avg': U(-s, s) with s = sqrt(magnitude / ((fan_in + fan_out) / 2)).
    MXNet initialises '*_bias' parameters to zero.
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(m.weight)
            s = math.sqrt(magnitude / ((fan_in + fan_out) / 2.0))
            with torch.no_grad():
                m.weight.uniform_(-s, s)
                m.bias.zero_()
    return model
