"""Four fixed-length OCR families. Each returns [batch, 4, 26]."""
import torch
from torch import nn

WIDTHS = {"xs": (16, 24, 48, 64), "xxs": (12, 16, 32, 48), "nano": (8, 16, 24, 32)}
BASE_NAMES = [f"{family}-{size}" for family in ("dense", "shared", "query", "dw") for size in WIDTHS]


QUERY_EXTRA = {"40": (8, 16, 32, 40), "56": (16, 24, 40, 56)}
NAMES = BASE_NAMES + [f"query-{size}" for size in QUERY_EXTRA]


class Shared(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.positions = nn.Linear(30, 4)
        self.classifier = nn.Linear(channels, 26)

    def forward(self, x):
        return self.classifier(self.positions(x.squeeze(2)).transpose(1, 2))


class Queries(nn.Module):
    """Two attention heads, four learned queries and horizontal position embeddings."""
    def __init__(self, c):
        super().__init__()
        self.d = c // 2
        self.position = nn.Parameter(torch.randn(1, 30, c) * 0.02)
        self.q = nn.Parameter(torch.randn(1, 2, 4, self.d))
        self.kv = nn.Linear(c, c * 2)
        self.classifier = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 26))

    def forward(self, x):
        seq = x.squeeze(2).transpose(1, 2) + self.position
        kv = self.kv(seq).reshape(-1, 30, 2, 2, self.d).permute(2, 0, 3, 1, 4)
        weights = ((self.q @ kv[0].transpose(-2, -1)) * self.d**-0.5).softmax(-1)
        return self.classifier((weights @ kv[1]).transpose(1, 2).flatten(2))


def build(name):
    family, size = name.split("-")
    if name not in NAMES:
        raise ValueError(name)
    widths = WIDTHS[size] if size in WIDTHS else QUERY_EXTRA[size]
    layers = []
    cin = 1
    for i, cout in enumerate(widths):
        for stride in ((2, 2) if i < 2 else (2, 1), 1):
            if family == "dw" and cin > 1:
                layers.extend([nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
                               nn.BatchNorm2d(cin), nn.ReLU(), nn.Conv2d(cin, cout, 1, bias=False)])
            else:
                layers.append(nn.Conv2d(cin, cout, 3, stride, 1, bias=False))
            layers.extend([nn.BatchNorm2d(cout), nn.ReLU()])
            cin = cout
    layers.append(nn.AvgPool2d((7, 1)))
    if family == "dense":
        layers.extend([nn.Conv2d(cin, 16, 1, bias=False), nn.BatchNorm2d(16),
                       nn.ReLU(), nn.Flatten(), nn.Linear(480, 104), nn.Unflatten(1, (4, 26))])
    elif family == "query":
        layers.append(Queries(cin))
    elif family in ("shared", "dw"):
        layers.append(Shared(cin))
    else:
        raise ValueError(name)
    return nn.Sequential(*layers)
