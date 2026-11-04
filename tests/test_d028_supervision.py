"""D-028 supervision distance. No dataset and no ODE."""

import torch

from ode.law_supervision import squared_distance


def test_squared_distance_skips_the_held_out_row():
    weight = torch.zeros(4, 6)
    theta = torch.ones(4, 6)
    theta[2] = 9.0
    distance = squared_distance(weight, theta, held=2)
    assert float(distance) == 3 * 6
