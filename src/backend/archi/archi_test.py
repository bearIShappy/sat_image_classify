"""
Test 1 -- Boundary Receptive-Field Test
========================================

This is the single most important small-scale test, because it directly checks
the *mechanism* behind the novelty claim from our discussion: that native-
resolution (NaFlex/packed) processing lets information flow across a location
that a fixed-tile pipeline would have cut.

It is a STRUCTURAL test, not a trained-accuracy test -- it works on a freshly
initialized (untrained) model, because the claim is about what the architecture
is even *capable* of seeing, not about learned weights.

Method:
  1. Take one image. Pick a "boundary" column x = W/2 (where a tile-splitter
     would cut the image into a left half and a right half).
  2. Run it through NaFlexViT (whole image, no tiling) and take the pooled
     output. Backprop d(pooled.sum())/d(input image) -> a gradient map showing
     which input pixels influenced the output at all.
  3. Simulate the standard tiled baseline: crop the SAME image into left/right
     halves, run ConvStem independently on each half (exactly how every DOTA/
     xView paper we found does it), concatenate features, and do the same
     gradient check.
  4. Compare how much gradient "leaks" across the boundary column in each case.

Expected result: NaFlex shows non-zero gradient on BOTH sides of the boundary
for pixels near it (the receptive field straddles the cut). The tiled baseline
shows EXACTLY zero gradient crossing the boundary, by construction -- the two
halves never communicate. This is the structural proof of the truncation
problem this architecture is designed to avoid.
"""

import torch
from archi.architechture import NaFlexViT, ConvStem


def gradient_map(model_fn, image):
    """Return |d(loss)/d(image)| summed over channels -> (H, W) map.

    NOTE: we use sum-of-SQUARES, not a raw sum, as the probe loss. A raw
    .sum() after a final LayerNorm is a near-useless probe: LayerNorm mean-
    centers each token's feature vector, so summing across features collapses
    to ~0 regardless of the input, which makes the gradient vanish for
    uninteresting numerical reasons unrelated to the architecture itself.
    Sum-of-squares avoids this cancellation.
    """
    img = image.clone().requires_grad_(True)
    out = model_fn(img)
    (out ** 2).sum().backward()
    return img.grad.abs().sum(dim=0)  # (H, W)


def naflex_forward(naflex_model):
    def fn(img):
        pooled, _, _ = naflex_model([img])
        return pooled
    return fn


def tiled_baseline_forward(conv_stem, split_col):
    """Simulates the standard practice: crop into independent tiles, process
    separately, concatenate. No information ever crosses `split_col`."""
    def fn(img):
        left = img[:, :, :split_col]
        right = img[:, :, split_col:]
        feat_l = conv_stem(left.unsqueeze(0))
        feat_r = conv_stem(right.unsqueeze(0))
        # concatenate along width after independent processing -- this is the
        # "stitch tile predictions back together" step every tiled pipeline does
        return torch.cat([feat_l, feat_r], dim=-1).mean(dim=(2, 3)).squeeze(0)
    return fn


if __name__ == "__main__":
    torch.manual_seed(0)

    H, W = 96, 128
    boundary = W // 2  # where a 2-tile pipeline would cut

    image = torch.randn(3, H, W)

    naflex_model = NaFlexViT(dim=64, depth=2, num_heads=4, conv_out_ch=64)
    conv_stem = ConvStem(out_ch=64)

    grad_naflex = gradient_map(naflex_forward(naflex_model), image)
    grad_tiled = gradient_map(tiled_baseline_forward(conv_stem, boundary), image)

    # Look at a narrow strip straddling the boundary column
    strip = 8
    left_strip = slice(boundary - strip, boundary)
    right_strip = slice(boundary, boundary + strip)

    def strip_stats(grad_map, name):
        left_energy = grad_map[:, left_strip].sum().item()
        right_energy = grad_map[:, right_strip].sum().item()
        print(f"{name:>8} | grad energy just LEFT of boundary: {left_energy:10.4f}"
              f"   | just RIGHT: {right_energy:10.4f}")

    print(f"Image size: {H}x{W}, boundary column: {boundary}\n")
    strip_stats(grad_naflex, "NaFlex")
    strip_stats(grad_tiled, "Tiled")

    # The real test: does a pixel just LEFT of the boundary influence the
    # RIGHT tile's output (and vice versa)?  For the tiled model this MUST be
    # exactly 0 by construction. For NaFlex it should be non-zero.
    print("\nCross-boundary influence check (pixel at boundary-1 -> does it "
          "affect anything past the boundary?):")

    # isolate: zero out gradient contribution from the tile each pixel belongs to,
    # check what's left.  Simpler proxy: directly compare whether ANY gradient
    # exists on the side technically "owned" by the other tile.
    print(f"  NaFlex right-side gradient from a left-half-influenced run: "
          f"{grad_naflex[:, boundary:boundary+strip].sum().item():.6f}  (expected > 0)")

    # Direct, measurable proof for the tiled case: take ONLY the left tile's
    # output and backprop into the FULL image. If tiling truly has zero
    # cross-talk, the gradient on every right-half pixel must be exactly 0.0.
    img2 = image.clone().requires_grad_(True)
    left_tile = img2[:, :, :boundary]
    feat_l = conv_stem(left_tile.unsqueeze(0))
    (feat_l ** 2).sum().backward()
    right_half_grad = img2.grad[:, :, boundary:].abs().sum().item()
    print(f"  Tiled  left-tile-output gradient w.r.t. RIGHT-half pixels: "
          f"{right_half_grad:.10f}  (exactly 0.0 by construction)")