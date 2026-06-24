"""
NaFlex-ViT: CNN Stem + NaFlex Tokenizer + Packed-Attention ViT
================================================================

Structural mapping to the design spec:

  Step 1 -- ConvStem            : native-resolution image -> dense feature map (C, H/8, W/8)
  Step 2 -- NaFlexTokenizer      : 1x1 conv "flex-patch" projection -> 1D token sequence
                                    + per-token (row, col) coordinates for dynamic 2D RoPE
  Step 3 -- pack_sequences /
            PackedAttention      : variable-length sequences concatenated into one packed
                                    batch, with a block-diagonal mask so tokens from image A
                                    never attend to tokens from image B.

No image is ever resized, cropped, or padded to a fixed square -- every image keeps its
native aspect ratio all the way through the network.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================================
# STEP 1 -- Conv Stem (feature extractor)
# ======================================================================================

class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """ResNet-style bottleneck: 1x1 reduce -> 3x3 (stride) -> 1x1 expand, + residual."""
    expansion = 4

    def __init__(self, in_ch, mid_ch, stride=1):
        super().__init__()
        out_ch = mid_ch * self.expansion
        self.reduce = nn.Conv2d(in_ch, mid_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv = nn.Conv2d(mid_ch, mid_ch, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_ch)
        self.expand = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

        self.shortcut = None
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x if self.shortcut is None else self.shortcut(x)
        out = self.act(self.bn1(self.reduce(x)))
        out = self.act(self.bn2(self.conv(out)))
        out = self.bn3(self.expand(out))
        return self.act(out + identity)


class ConvStem(nn.Module):
    """
    Variable-resolution conv stem.

    Input  : (B, 3, H, W)      H, W are arbitrary -- no resize/crop/pad
    Output : (B, out_ch, H/8, W/8)

    Downsampling math: stem conv (stride 2) -> stage1 bottleneck (stride 2)
                        -> stage2 bottleneck (stride 2) = 2*2*2 = 8x total.
    """

    def __init__(self, in_ch=3, stem_ch=64, out_ch=256, stage_mid_chs=(32, 64)):
        super().__init__()
        self.stem = ConvBNAct(in_ch, stem_ch, kernel_size=7, stride=2, padding=3)  # /2
        chs = stem_ch
        stages = []
        for mid_ch in stage_mid_chs:
            stages.append(Bottleneck(chs, mid_ch, stride=2))  # each halves H,W again
            chs = mid_ch * Bottleneck.expansion
        self.stages = nn.ModuleList(stages)
        self.out_proj = nn.Conv2d(chs, out_ch, 1, bias=False) if chs != out_ch else nn.Identity()

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.out_proj(x)


# ======================================================================================
# STEP 2 -- NaFlex Linear Tokenizer + dynamic 2D positional info
# ======================================================================================

class NaFlexTokenizer(nn.Module):
    """
    Treats each remaining (H', W') feature-map cell as a "pixel":
      1. Flex-patching: 1x1 conv projects channel dim C -> transformer dim D
      2. Flattens the grid into a 1D token sequence of length N = H' * W'
      3. Returns the exact (row, col) grid index of every token, which downstream
         attention layers use to compute position dynamically (2D RoPE) instead of
         relying on a fixed, pre-baked positional embedding table.
    """

    def __init__(self, in_ch, dim):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=1)
        self.dim = dim

    def forward(self, feat_map):
        # feat_map: (C, H', W') -- single image (each image keeps its own H', W')
        feat_map = self.proj(feat_map.unsqueeze(0)).squeeze(0)  # (D, H', W')
        D, Hp, Wp = feat_map.shape
        tokens = feat_map.flatten(1).transpose(0, 1)  # (N, D),  N = Hp * Wp

        row_idx = torch.arange(Hp, device=feat_map.device).repeat_interleave(Wp)  # (N,)
        col_idx = torch.arange(Wp, device=feat_map.device).repeat(Hp)             # (N,)
        return tokens, row_idx, col_idx


# ======================================================================================
# Dynamic 2D RoPE -- computed exactly from (row, col), no interpolation needed
# ======================================================================================

class RotaryEmbedding2D(nn.Module):
    """
    Axial 2D RoPE: splits each head's dim in half, rotates one half using the
    token's row index and the other half using its column index. Because it is
    computed directly from the integer (row, col) coordinates, it works for *any*
    H', W' without bicubic interpolation of a fixed-size embedding table.
    """

    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        assert head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D axial RoPE"
        half = head_dim // 2
        freqs = 1.0 / (base ** (torch.arange(0, half, 2).float() / half))
        self.register_buffer("freqs", freqs, persistent=False)

    def _cos_sin(self, idx):
        freqs = idx[:, None].float() * self.freqs[None, :]   # (N, half/2)
        emb = torch.cat([freqs, freqs], dim=-1)               # (N, half)
        return emb.cos(), emb.sin()

    def forward(self, row_idx, col_idx):
        cos_r, sin_r = self._cos_sin(row_idx)
        cos_c, sin_c = self._cos_sin(col_idx)
        cos = torch.cat([cos_r, cos_c], dim=-1)  # (N, head_dim)
        sin = torch.cat([sin_r, sin_c], dim=-1)  # (N, head_dim)
        return cos, sin


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    # q, k: (1, H, N, Dh)   cos, sin: (N, Dh)
    cos, sin = cos[None, None], sin[None, None]
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return q, k


# ======================================================================================
# STEP 3 -- Sequence packing + masked attention
# ======================================================================================

def pack_sequences(token_list, row_list, col_list):
    """
    Concatenate per-image (N_i, D) token tensors into a single packed sequence,
    and build a block-diagonal boolean mask so a token only attends within its
    own image (this is the "no padding tensors" fix from the spec).
    """
    image_ids = torch.cat([
        torch.full((t.shape[0],), i, dtype=torch.long, device=t.device)
        for i, t in enumerate(token_list)
    ])
    tokens = torch.cat(token_list, dim=0)
    rows = torch.cat(row_list, dim=0)
    cols = torch.cat(col_list, dim=0)
    if len(token_list) == 1:
        attn_mask = torch.tensor(True, device=tokens.device)
    else:
        attn_mask = image_ids[:, None] == image_ids[None, :]  # True == "allowed to attend"
    return tokens, rows, cols, attn_mask, image_ids


class PackedAttention(nn.Module):
    """Multi-head self-attention over a packed sequence with 2D RoPE + a block mask."""

    def __init__(self, dim, num_heads, use_rope=True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.use_rope = use_rope
        if use_rope:
            self.rope = RotaryEmbedding2D(self.head_dim)

    def forward(self, x, row_idx, col_idx, attn_mask):
        N, D = x.shape
        qkv = self.qkv(x).reshape(N, 3, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        q, k, v = qkv[0].unsqueeze(0), qkv[1].unsqueeze(0), qkv[2].unsqueeze(0)  # (1,H,N,Dh)

        if self.use_rope:
            cos, sin = self.rope(row_idx, col_idx)
            q, k = apply_rope(q, k, cos, sin)

        if attn_mask.all():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None)
        else:
            # Use boolean mask directly, avoiding float32 N^2 allocation
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # (1,H,N,Dh)
        out = out[0].transpose(0, 1).reshape(N, D)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, dim, hidden_mult=4):
        super().__init__()
        hidden = dim * hidden_mult
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Standard pre-LN ViT block, operating on the packed sequence."""

    def __init__(self, dim, num_heads, use_rope=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PackedAttention(dim, num_heads, use_rope)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x, row_idx, col_idx, attn_mask):
        x = x + self.attn(self.norm1(x), row_idx, col_idx, attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


# ======================================================================================
# Full model: ConvStem -> NaFlexTokenizer -> pack -> Transformer stack
# ======================================================================================

class NaFlexViT(nn.Module):
    def __init__(self, dim=256, depth=6, num_heads=8, conv_out_ch=256, use_rope=True):
        super().__init__()
        self.conv_stem = ConvStem(out_ch=conv_out_ch)
        self.tokenizer = NaFlexTokenizer(conv_out_ch, dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, num_heads, use_rope) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.dim = dim

    def forward(self, images):
        """
        images: list of (3, H_i, W_i) tensors -- each can have a different,
                native, non-square resolution.

        Returns:
            pooled    : (B, D)        mean-pooled per-image embedding
            tokens    : (N_total, D)  packed per-token features after the full stack
            image_ids : (N_total,)    which image each packed token belongs to
        """
        token_list, row_list, col_list = [], [], []
        for img in images:
            feat = self.conv_stem(img.unsqueeze(0)).squeeze(0)        # (C, H', W')
            tokens, rows, cols = self.tokenizer(feat)                  # (N,D),(N,),(N,)
            token_list.append(tokens)
            row_list.append(rows)
            col_list.append(cols)

        x, rows, cols, attn_mask, image_ids = pack_sequences(token_list, row_list, col_list)

        for blk in self.blocks:
            x = blk(x, rows, cols, attn_mask)
        x = self.norm(x)

        B = len(images)
        pooled = torch.zeros(B, self.dim, device=x.device, dtype=x.dtype)
        counts = torch.zeros(B, device=x.device, dtype=x.dtype)
        pooled.index_add_(0, image_ids, x)
        counts.index_add_(0, image_ids, torch.ones_like(image_ids, dtype=x.dtype))
        pooled = pooled / counts.unsqueeze(1)

        return pooled, x, image_ids


# ======================================================================================
# Demo
# ======================================================================================

if __name__ == "__main__":
    torch.manual_seed(0)

    model = NaFlexViT(dim=128, depth=4, num_heads=4, conv_out_ch=128)

    # Three genuinely different native resolutions / aspect ratios in one batch.
    images = [
        torch.randn(3, 224, 224),  # square
        torch.randn(3, 160, 320),  # wide
        torch.randn(3, 96, 64),    # tall, small
    ]

    pooled, tokens, image_ids = model(images)

    print("pooled (per-image) shape:", pooled.shape)
    print("packed tokens shape     :", tokens.shape)
    print("tokens per image        :", torch.bincount(image_ids).tolist())