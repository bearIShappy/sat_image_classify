"""
model_summary.py
=================
Prints a layer-by-layer table of the NaFlexViT model: every layer's name,
its input shape, its output shape, and how many learnable numbers (parameters)
it has. This is the same idea as Keras's model.summary() or torchsummary,
but written by hand because our model takes a LIST of differently-shaped
images instead of one fixed-size batch tensor (which breaks most off-the-
shelf summary tools).

Run it:  python3 model_summary.py
"""

import torch
import torch.nn as nn
from architechture import NaFlexViT


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def shape_str(x):
    if isinstance(x, torch.Tensor):
        return str(tuple(x.shape))
    if isinstance(x, (tuple, list)) and len(x) > 0 and isinstance(x[0], torch.Tensor):
        return str(tuple(x[0].shape)) + f" (+{len(x)-1} more)" if len(x) > 1 else str(tuple(x[0].shape))
    return str(x)


def summarize(model, sample_images):
    rows = []

    # Only hook "leaf" modules -- the actual computational layers
    # (Conv2d, Linear, LayerNorm, BatchNorm2d, GELU) -- not container
    # modules like ConvStem or TransformerBlock, which just group leaves.
    leaf_types = (nn.Conv2d, nn.Linear, nn.LayerNorm, nn.BatchNorm2d, nn.GELU, nn.Identity)

    def make_hook(name):
        def hook(module, inputs, output):
            in_shape = shape_str(inputs[0]) if len(inputs) else "?"
            out_shape = shape_str(output)
            rows.append((name, type(module).__name__, in_shape, out_shape, count_params(module)))
        return hook

    handles = []
    for name, module in model.named_modules():
        if isinstance(module, leaf_types):
            handles.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(sample_images)

    for h in handles:
        h.remove()

    # ---- print as a table ----
    header = f"{'Layer (path in model)':45} {'Type':12} {'Input shape':22} {'Output shape':22} {'# Params':>10}"
    print(header)
    print("-" * len(header))
    total_params = 0
    seen_params = set()
    for name, typ, in_shape, out_shape, n_params in rows:
        print(f"{name:45} {typ:12} {in_shape:22} {out_shape:22} {n_params:>10,}")
        if name not in seen_params:
            total_params += n_params
            seen_params.add(name)

    print("-" * len(header))
    print(f"Total learnable parameters (all layers): {count_params(model):,}")
    print(f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


if __name__ == "__main__":
    torch.manual_seed(0)

    model = NaFlexViT(dim=64, depth=2, num_heads=4, conv_out_ch=64)
    model.eval()

    # one small sample image so the printed shapes stay readable
    sample = [torch.randn(3, 64, 64)]

    print("Running one sample image of shape (3, 64, 64) through the model")
    print("to record every layer's input/output shape...\n")
    summarize(model, sample)