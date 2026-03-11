import torch
from torch import nn

from src.model.modules import GroupNorm, Silu, Residual, DownSample, Upsample

class Codebook(nn.Module):
    def __init__(self, n_quantization, latent_dim, beta):
        super().__init__()
        self.n_quantization = n_quantization
        self.latent_dim = latent_dim
        self.embedding = nn.Embedding(self.n_quantization, self.latent_dim)
      #  self.embedding.weight.data.uniform_(-1.0 / self.n_quantization, 1.0 / self.n_quantization)
        self.embedding.weight.data.uniform_(-1.0, 1.0)

        self.beta = beta

    def forward(self, z): # within the latent space
        # (batch_size, D, H, W) -> (bs, H, W, D)
        z = z.permute(0, 2, 3, 1).contiguous() # needer for view later idk why (todo)
        z_flattened = z.view(-1, self.latent_dim) # (bs*H*W, D)

        '''
        with torch.no_grad():
            w = self.embedding.weight      # (K, D)
            # norme L2 sur la dim des features
            norm = w.norm(dim=1, keepdim=True).clamp(min=1e-6)
            w_unit = w / norm
            self.embedding.weight.copy_(w_unit)
        
        z_flattened = torch.nn.functional.normalize(z_flattened, dim=1)
        '''
        # keep dim ca laisse 1 dans la dim

        # eculidean distance || zi - ek ||
        # (bshw, 1) + (n_quantization,) + (bswh, n_quantization)
        d = torch.sum(z_flattened**2, dim=1, keepdim=True)+ \
            torch.sum(self.embedding.weight**2, dim=1) - 2*(torch.matmul(z_flattened, self.embedding.weight.t()))
    
        # d -> (bs * h * w, n_quantization)
        min_index = torch.argmin(d, dim=1) # list of index 
        z_q = self.embedding(min_index).view(z.shape) # (BHW, D) -> (B, H, W, D)
        loss = torch.mean((z_q.detach() - z)**2) + self.beta * torch.mean((z_q - z.detach())**2)

        z_q = z+ (z_q - z).detach() # en forward le decodeur recoit bien zq
        # grace au detach, le grad est derivé de z donc 1
        # en backward on fait comme si on avait pas fait le argmin et on garde le latent 'brut' car argmin pas différentiable
        # = stop gradient operation
        z_q = z_q.permute(0, 3, 1, 2) # bs, D, h, w

        return z_q, min_index, loss


class Codebook_v2(nn.Module):
    def __init__(self, n_quantization, latent_dim, beta=0.25, decay=0.99):
        super().__init__()
        self.n_quantization = n_quantization
        self.latent_dim = latent_dim
        self.beta = beta
        self.decay = decay
        
        self.embedding = nn.Embedding(self.n_quantization, self.latent_dim)
        self.embedding.weight.data.uniform_(-1.0, 1.0)
        
        # EMA buffers
        self.register_buffer('ema_cluster_size', torch.zeros(n_quantization))
        self.register_buffer('ema_w', self.embedding.weight.data.clone())
        
    def forward(self, z):
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flattened = z.view(-1, self.latent_dim)
        
        # Distance
        d = torch.sum(z_flattened**2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - \
            2 * torch.matmul(z_flattened, self.embedding.weight.t())
        
        min_index = torch.argmin(d, dim=1)
        z_q = self.embedding(min_index).view(z.shape)
        
        # EMA update pendant training
        if self.training:
            with torch.no_grad():
                encodings = torch.zeros(min_index.shape[0], self.n_quantization, device=z.device)
                encodings.scatter_(1, min_index.unsqueeze(1), 1)
                
                # Update cluster size
                self.ema_cluster_size = self.ema_cluster_size * self.decay + \
                                         (1 - self.decay) * torch.sum(encodings, 0)
                
                # Laplace smoothing
                n = torch.sum(self.ema_cluster_size)
                self.ema_cluster_size = ((self.ema_cluster_size + 1e-5) / 
                                          (n + self.n_quantization * 1e-5) * n)
                
                # Update embeddings
                dw = torch.matmul(encodings.t(), z_flattened.detach())
                self.ema_w.data = self.ema_w.data * self.decay + (1 - self.decay) * dw
                
                # Normalize
                self.embedding.weight.data = self.ema_w / self.ema_cluster_size.unsqueeze(1)

                del encodings
                del dw
        
        loss = self.beta * torch.mean((z_q.detach() - z)**2)
        
        
        z_q = z + (z_q - z).detach()
        z_q = z_q.permute(0, 3, 1, 2)
        
        return z_q, min_index, loss
 

    def compute_perplexity(self, min_index, num_embeddings):

        if isinstance(min_index, list):
            min_index = torch.cat(min_index)

        min_index = min_index.flatten()
        counts = torch.bincount(min_index, minlength=num_embeddings)

        code_used = (counts > 0).sum().item()
        probs = counts.float() / counts.sum()

        probs = probs[probs > 0]

        entropy = -torch.sum(probs * torch.log(probs + 1e-10))
        
        perplexity = torch.exp(entropy).item()

        return perplexity