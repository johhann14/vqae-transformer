import torch
from torch import nn

from src.model.modules import GroupNorm, Silu, Residual, DownSample, Upsample


class Encoder(nn.Module):
    def __init__(self, C1, C2, latent_dim):
        super().__init__()

        self.conv_in = nn.Conv2d(in_channels=3, out_channels=C1, kernel_size=3, padding=1, stride=1)

        #block 1
        self.resblock1 = Residual(in_channels=C1, out_channels=C2)
        self.down1 = DownSample(in_channels=C2, out_channels=C2)

        #block 2
        self.resblock2 = Residual(in_channels=C2, out_channels=C2)
        self.down2 = DownSample(in_channels=C2, out_channels=C2)

        #block 3
        self.resblock3 = Residual(in_channels=C2, out_channels=C2)

        #block out
        self.norm_out = GroupNorm(C2)
        self.conv_out = nn.Conv2d(in_channels=C2, out_channels=latent_dim, kernel_size=1, padding=0, stride=1)
        self.silu = Silu()

    def forward(self, X):
        X = self.conv_in(X)
        X = self.down1(self.resblock1(X))
        X = self.down2(self.resblock2(X))
        X = self.resblock3(X)
        X = self.silu(self.norm_out(X))
        return self.conv_out(X) #(nz, 16, 16)

