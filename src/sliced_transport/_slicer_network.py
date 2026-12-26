# SPDX-License-Identifier: MIT
"""The network of :class:`~sliced_transport.LearnedSlicer`, in a file that is only imported with PyTorch."""

from torch import nn


class SlicerNetwork(nn.Module):
    """A linear function of the points (n, d), plus a network with ReLU units if there are hidden layers."""

    def __init__(self, d, hidden):
        super().__init__()
        self.linear = nn.Linear(d, 1, bias=False)
        widths, layers = (d, *hidden), []
        for i, o in zip(widths, widths[1:]):
            layers += [nn.Linear(i, o), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Linear(widths[-1], 1)) if hidden else None

    def forward(self, x):
        return self.linear(x) if self.net is None else self.linear(x) + self.net(x)
