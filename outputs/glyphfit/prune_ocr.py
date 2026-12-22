"""Physically remove channels from Medium to form a Small-shaped network."""

from train_ocr import ROOT, net, t

src = net("medium")
src.load_state_dict(
    t.load(ROOT / "models/medium/best.pt", map_location="cpu", weights_only=True)
)
dst = net("small")
idx = t.arange(1)
with t.no_grad():
    for i in range(0, 24, 3):
        weight = src[i].weight[:, idx]
        # Preserve filters with high BN scale and retained input energy.
        energy = weight.square().sum((1, 2, 3)) / src[i].weight.square().sum(
            (1, 2, 3)
        ).clamp_min(1e-9)
        score = src[i + 1].weight.abs() * energy.sqrt()
        idx = score.topk(dst[i].out_channels).indices.sort().values
        dst[i].weight.copy_(weight[idx])
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(dst[i + 1], name).copy_(getattr(src[i + 1], name)[idx])
    dst[-2].weight.copy_(src[-2].weight.reshape(104, -1, 15)[:, idx].flatten(1))
    dst[-2].bias.copy_(src[-2].bias)
t.save(dst.state_dict(), ROOT / "models/medium/pruned.pt")
