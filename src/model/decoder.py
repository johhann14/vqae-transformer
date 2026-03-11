import torch
from torch import nn

from src.model.modules import GroupNorm, Silu, Residual, DownSample, Upsample

class Decoder(nn.Module):
    def __init__(self, latent_dim, C2, C1):
        super().__init__()
        
        self.conv_in = nn.Conv2d(in_channels=latent_dim, out_channels=C2, kernel_size=3, padding=1, stride=1)

        #block 1
        self.resblock1 = Residual(in_channels=C2, out_channels=C2)
        self.up1 = Upsample(in_channels=C2, out_channels=C2)

        #block 2
        self.resblock2 = Residual(in_channels=C2, out_channels=C2)
        self.up2 = Upsample(in_channels=C2, out_channels=C2)

        #block3
        self.resblock3 = Residual(in_channels=C2, out_channels=C1)

        #block out
        self.norm_out = GroupNorm(C1)
        self.silu = Silu()
        self.conv_out = nn.Conv2d(in_channels=C1, out_channels=3, kernel_size=3, padding=1, stride=1)
        

    def forward(self, X):
        X = self.conv_in(X)
        X = self.up1(self.resblock1(X))
        X = self.up2(self.resblock2(X))
        X = self.resblock3(X)
        X = self.silu(self.norm_out(X))
        out = self.conv_out(X)
        return torch.tanh(out)