import torch
import torch.nn as nn

class SimpleFPN(nn.Module):
    """
    Lightweight CPU-friendly FPN.
    Since NaFlexViT outputs a single packed 1D sequence of tokens with variable resolution,
    this FPN acts as a projection layer on the 1D tokens to satisfy pipeline requirements
    without breaking the token-center geometry.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        if isinstance(in_channels, list):
            in_channels = in_channels[-1]
            
        self.proj = nn.Linear(in_channels, out_channels)
        
    def forward(self, features):
        """
        features: List[Tensor], expected to contain [tokens] from NaFlexViT
        Returns List[Tensor]
        """
        if isinstance(features, list):
            x = features[-1]
        else:
            x = features
            
        out = self.proj(x)
        return [out]
