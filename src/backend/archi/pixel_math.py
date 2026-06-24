"""
step_by_step_pixel_math.py
============================
This script does NOT use the real-sized model. It uses a deliberately TINY
image and TINY layer sizes so every number can actually be printed and read,
not just shapes. The goal is to watch one image's pixel values get
transformed, layer by layer, with real numbers.

We use a 3-channel, 8x8 image (so it's small enough to print in full).
We use very small channel counts (4, 8) instead of the real model's 64-256,
purely so the printouts are readable. The MATH is identical to the real
model -- only the sizes are shrunk.

Run it:  python3 step_by_step_pixel_math.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ======================================================================
# 0. THE INPUT IMAGE
# ======================================================================
section("STEP 0 -- The raw input image")

# A tiny 3-channel (RGB-like), 8x8 pixel image. Real values, not random
# noise this time -- let's make it a simple pattern so you can SEE structure:
# left half bright, right half dark. This will let us watch how that
# boundary survives (or doesn't) through the network.
H, W = 4, 4
image = torch.zeros(3, H, W)
image[:, :, :W // 2] = 1.0   # left half = 1.0 (bright)
image[:, :, W // 2:] = -1.0  # right half = -1.0 (dark)

print(f"Image shape: {tuple(image.shape)}  (channels, height, width)")
print("Channel 0 (e.g. 'Red') pixel values:")
print(image[0])


# ======================================================================
# 1. CONV STEM -- one small convolution layer
# ======================================================================
section("STEP 1 -- One convolution layer (the conv stem, simplified)")

# A real conv layer slides a small kernel (e.g. 3x3) across the image and,
# at every position, computes a weighted sum of the pixels under the kernel.
# Let's use a 3x3 kernel, stride 2 (so output is roughly half size), and
# just 2 output channels so we can print everything.

conv1 = nn.Conv2d(in_channels=3, out_channels=2, kernel_size=3, stride=2, padding=1)

print("Conv layer weight shape:", tuple(conv1.weight.shape),
      " -> (out_channels=2, in_channels=3, kernel_h=3, kernel_w=3)")
print("This means: for EACH of the 2 output channels, there are 3x9=27 numbers")
print("that get multiplied against a 3x3x3 patch of the input image and summed.\n")

feat1 = conv1(image.unsqueeze(0))  # add a fake batch dim of size 1
print(f"Output shape: {tuple(feat1.shape)}  (batch, out_channels, H', W')")
print("Output channel 0 values (this is the new 'feature map'):")
print(feat1[0, 0])

print("\n--- Let's verify ONE output number by hand ---")
# Output pixel (0,0) of channel 0 came from a 3x3x3 patch of the input
# (with padding=1, the very first patch includes one row/col of zero-padding)
padded = F.pad(image, (1, 1, 1, 1))  # pad H and W by 1 on each side
patch = padded[:, 0:3, 0:3]  # the 3x3x3 patch the kernel first looks at
kernel = conv1.weight[0]      # the 3x3x3 kernel for output channel 0
bias = conv1.bias[0]
manual_value = (patch * kernel).sum() + bias
print(f"Manual calculation: sum(patch * kernel) + bias = {manual_value.item():.4f}")
print(f"PyTorch's own answer at [0,0]:                  {feat1[0,0,0,0].item():.4f}")
print("(They match -- this IS the entire 'convolution' operation: multiply, sum, add bias.)")


# ======================================================================
# 2. ACTIVATION (GELU) + BATCHNORM, briefly
# ======================================================================
section("STEP 1b -- Activation function (GELU)")

print("GELU is just a fixed nonlinear function applied to every number,")
print("independently, no learnable weights. Formula (approx): x * Phi(x)")
print("where Phi is the normal-distribution cumulative function.\n")

before = feat1[0, 0]
after = F.gelu(before)
print("Before GELU:")
print(before)
print("After GELU:")
print(after)
print("\nNotice: large positive numbers pass through almost unchanged,")
print("very negative numbers get pushed toward 0 -- this is what makes it 'nonlinear'.")

feat1_activated = F.gelu(feat1)


# ======================================================================
# 3. TOKENIZER -- turn the feature map into a sequence of token vectors
# ======================================================================
section("STEP 2 -- NaFlex Tokenizer: feature map -> sequence of tokens")

C, Hp, Wp = feat1_activated.shape[1], feat1_activated.shape[2], feat1_activated.shape[3]
print(f"Feature map shape going in: (C={C}, H'={Hp}, W'={Wp})")
print(f"We are going to treat each of the {Hp*Wp} spatial positions as one 'token'.\n")

# 1x1 conv = a per-pixel linear projection. Let's project from C=2 channels
# to D=3 channels (token dimension), so we can still print it fully.
proj = nn.Conv2d(C, 3, kernel_size=1)
projected = proj(feat1_activated)  # (1, 3, Hp, Wp)
print(f"After 1x1 conv projection, shape: {tuple(projected.shape)}  (channels now D=3)")

tokens = projected.flatten(2).squeeze(0).transpose(0, 1)  # (N, D)
print(f"\nFlattened into a token sequence, shape: {tuple(tokens.shape)}  "
      f"({Hp*Wp} tokens, each a {tokens.shape[1]}-dim vector)")
print("All tokens (each row is one token's vector):")
print(tokens)

row_idx = torch.arange(Hp).repeat_interleave(Wp)
col_idx = torch.arange(Wp).repeat(Hp)
print(f"\nEach token also remembers WHERE it came from in the original grid:")
for i in range(min(6, tokens.shape[0])):
    print(f"  token {i}: came from feature-map position (row={row_idx[i].item()}, "
          f"col={col_idx[i].item()})")
print(f"  ... ({tokens.shape[0]} tokens total)")


# ======================================================================
# 4. ROTARY POSITION ENCODING (RoPE) -- inject position into a couple tokens
# ======================================================================
section("STEP 2b -- 2D Rotary Position Encoding (RoPE), for 2 example tokens")

head_dim = 4  # must be divisible by 4
half = head_dim // 2
base = 10000.0
freqs = 1.0 / (base ** (torch.arange(0, half, 2).float() / half))
print(f"RoPE frequencies (fixed, not learned): {freqs}")

def cos_sin_for(idx_value):
    f = idx_value * freqs
    emb = torch.cat([f, f])
    return emb.cos(), emb.sin()

print("\nToken 0 is at (row=0, col=0). Token 1 is at (row=0, col=1).")
for i, (r, c) in enumerate([(0, 0), (0, 1)]):
    cos_r, sin_r = cos_sin_for(torch.tensor(float(r)))
    cos_c, sin_c = cos_sin_for(torch.tensor(float(c)))
    cos = torch.cat([cos_r, cos_c])
    sin = torch.cat([sin_r, sin_c])
    print(f"\n  Token {i} (row={r}, col={c}):")
    print(f"    cos values: {cos}")
    print(f"    sin values: {sin}")
print("\nThese cos/sin numbers get multiplied into the Query and Key vectors")
print("of attention (next step) -- that's literally how the model learns 'where' a token is.")


# ======================================================================
# 5. SELF-ATTENTION -- the actual Q, K, V, scores, softmax, output
# ======================================================================
section("STEP 3 -- Self-Attention: Q, K, V and the attention matrix")

D = tokens.shape[1]  # 3
N = tokens.shape[0]  # number of tokens
print(f"We have N={N} tokens, each D={D}-dimensional.")
print("Attention has 3 weight matrices: W_q, W_k, W_v, each (D x D).")
print("Every token gets turned into a Query, a Key, and a Value vector.\n")

Wq = torch.randn(D, D) * 0.5
Wk = torch.randn(D, D) * 0.5
Wv = torch.randn(D, D) * 0.5

Q = tokens @ Wq   # (N, D)
K = tokens @ Wk   # (N, D)
V = tokens @ Wv   # (N, D)

print("Q (queries) -- 'what is each token looking for':")
print(Q)
print("\nK (keys) -- 'what does each token offer':")
print(K)
print("\nV (values) -- 'what each token actually contributes if attended to':")
print(V)

print("\n--- Attention scores: Q @ K^T / sqrt(D) ---")
scores = (Q @ K.transpose(0, 1)) / (D ** 0.5)
print("Raw scores (before softmax), shape", tuple(scores.shape), ":")
print(scores)
print("\nEntry [i, j] = how much token i should attend to token j.")
print("Right now ALL tokens can see all other tokens (no mask yet).")

attn_weights = F.softmax(scores, dim=-1)
print("\nAfter softmax (each row now sums to 1.0 -- a probability distribution"
      " over which tokens to attend to):")
print(attn_weights)
print("\nRow sums (should all be 1.0):", attn_weights.sum(dim=-1))

output = attn_weights @ V
print("\n--- Final attention output: attn_weights @ V ---")
print(output)
print("\nThis is what each token's vector becomes after 'looking at' all other")
print("tokens, weighted by how relevant they are.")


# ======================================================================
# 6. WHAT THE MASK CHANGES (packing two images together)
# ======================================================================
section("STEP 3b -- What changes if we pack a 2nd image's tokens in, with masking")

print("Imagine we packed 2 extra tokens belonging to a DIFFERENT image onto")
print("the end of our sequence. Without a mask, our 4 real tokens would also")
print("attend to those foreign tokens -- contaminating the result.")
print("The mask simply sets those score entries to -infinity BEFORE softmax,")
print("so softmax assigns them exactly 0 probability. Example:\n")

fake_scores = torch.cat([scores, torch.randn(N, 2)], dim=1)  # add 2 fake columns
fake_scores_full = torch.cat([fake_scores,
                               torch.cat([torch.randn(2, N), torch.randn(2, 2)], dim=1)], dim=0)
print("Scores with 2 foreign tokens appended (last 2 rows/cols = other image):")
print(fake_scores_full)

mask = torch.ones(N + 2, N + 2, dtype=torch.bool)
mask[:N, N:] = False  # our tokens can't see their tokens
mask[N:, :N] = False  # their tokens can't see ours
masked_scores = fake_scores_full.masked_fill(~mask, float('-inf'))
print("\nSame scores AFTER masking (foreign entries set to -inf):")
print(masked_scores)

masked_weights = F.softmax(masked_scores, dim=-1)
print("\nAfter softmax -- notice columns 4 and 5 (the foreign tokens) are now")
print("EXACTLY 0.0 probability for our 4 tokens (rows 0-3):")
print(masked_weights)


print("\n" + "=" * 70)
print("End of walkthrough. Every number above came from real PyTorch ops --")
print("nothing was hand-faked. The real model just does this same math with")
print("much bigger matrices (64-256 channels, many more tokens, multiple heads).")
print("=" * 70)