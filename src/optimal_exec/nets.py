"""Neural networks shared by the solvers."""

from __future__ import annotations

from torch import Tensor, nn


class MLP(nn.Module):
    """Fully connected network with a smooth activation (tanh by default).

    tanh is needed when second derivatives are taken (PINN in T3). Inputs
    should already be normalised (e.g. t/T, q/q_scale, y/y_scale).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int = 64,
        depth: int = 3,
        activation: type[nn.Module] = nn.Tanh,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        dims = [in_dim] + [width] * depth
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), activation()]
        layers.append(nn.Linear(dims[-1], out_dim))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
