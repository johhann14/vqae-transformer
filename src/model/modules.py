from torch import nn
import torch
import math

class GroupNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=16, num_channels=channels, eps=1e-6, affine=True)

    def forward(self, X):
        return self.gn(X)

class Silu(nn.Module):
    def forward(self, X):
        return X * torch.sigmoid(X)
    

class Residual(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.gn1 = GroupNorm(in_channels)
        self.gn2 = GroupNorm(out_channels)
        self.silu1 = Silu()
        self.silu2 = Silu()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, stride=1)
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1, stride=1)

        if in_channels != out_channels:
            self.channel_up = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, padding=0, stride=1)
     

    def forward(self, X):
        Y = self.silu1(self.gn1(X))
        Y = self.conv1(Y)
        Y = self.silu2(self.gn2(Y))
        Y = self.conv2(Y)
        if self.in_channels != self.out_channels:
            return self.channel_up(X) + Y
        else:
            return Y + X
        

class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=4, padding=1, stride=2) 

    def forward(self, X):
        return self.conv(X)
                

class Upsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, stride=1)

    def forward(self, X):
        X = nn.functional.interpolate(X, scale_factor=2, mode="bilinear")
        X = self.conv(X)
        return X
    


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.Wk = nn.Linear(in_features=config.embedding_dim, out_features=config.embedding_dim)
        #query W
        self.Wq = nn.Linear(in_features=config.embedding_dim, out_features=config.embedding_dim)
        #value W
        self.Wv = nn.Linear(in_features=config.embedding_dim, out_features=config.embedding_dim)
        
        # regularization
        self.attn_drop = nn.Dropout(config.attn_pdrop)
        self.resid_drop= nn.Dropout(config.resid_pdrop)

        #output projection
        self.proj= nn.Linear(config.embedding_dim, config.embedding_dim)

        #mask to not see the future
        mask = torch.tril(torch.ones(config.block_size, config.block_size))

        if config.n_unmasked is not None:
            mask[:config.n_unmasked, :config.n_unmasked] = 1

        # register_buffer : save mask into the model but not a trainable parameter
        self.register_buffer("mask", mask.view(1,1, config.block_size, config.block_size))
        self.n_head = config.n_head


    def forward(self, X, layer_past=None):
        # dk = d_model / h 
        # X : (B, T, latent_dim)
        B, T, C = X.size()
        k = self.Wk(X) # (B, T, latent_dim) 
        # (B, T, C) -> (B, T, n_head, dk) -> (B, n_head, T, dk)
        # take the keys in its whole and split it in n_head diffrent keys 
        k = k.view(B, T, self.n_head, C// self.n_head).transpose(1,2)


        # do the same
        q = self.Wq(X).view(B, T, self.n_head, C// self.n_head).transpose(1,2)
        v = self.Wv(X).view(B, T, self.n_head, C//self.n_head).transpose(1,2)

        present = torch.stack((k,v)) # (2, B, h, T, dk) ?
        if layer_past is not None:
            past_key, past_value = layer_past
            k = torch.cat((past_key, k), dim=2) # k : (B, n_head, T + n_token_to_generate, dk)
            v = torch.cat((past_value, v), dim=2)

        # q dot k : neeed to transpose k and then @ (two last dim is mat mat mul)
        # the first N-2 dim work as batches 
        attention = q @ k.transpose(-2, -1) * (1. / math.sqrt(k.size(-1))) # / dk
        # B, n_head, T, T
        if layer_past is None:
            #mask (1, 1, block_size, block_size)
            attention = attention.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))

        attention = nn.functional.softmax(attention, dim=-1) # memo : dim selon ou on traverse 
        attention = self.attn_drop(attention)

            # (B, h, T, T) @ (B, h, T, dk) -> (B, h, T, dk)
        Y = attention @ v 
        Y = Y.transpose(1,2) # B, T, h, dw
        Y = Y.contiguous().view(B, T, C) # on re-assemble toutes les têtes
            
        Y = self.resid_drop(self.proj(Y)) # on aura une cl des différentes tetes ?
        return Y, present
            
# gpt2-block  architecture
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embedding_dim)
        self.ln2 = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        # B T C
        self.mlp = nn.Sequential(
            nn.Linear(config.embedding_dim, 4 * config.embedding_dim),
            nn.GELU(),
            nn.Linear(4 * config.embedding_dim, config.embedding_dim),
            nn.Dropout(p=config.resid_pdrop)
        )

    def forward(self, X, layer_past=None, return_present=False):
        if return_present:
            assert not self.training
        attention, present = self.attention(self.ln1(X), layer_past=layer_past)

        X = X + attention
        X = X + self.mlp(self.ln2(X))

        if layer_past is not None or return_present:
            return X, present
        return X
