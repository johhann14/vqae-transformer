from torch import nn
import torch

from src.model.encoder import Encoder
from src.model.decoder import Decoder
from src.model.codebook import Codebook, Codebook_v2

class VQGAN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.device = config.device
        self.encoder = Encoder(C1=config.C1, C2=config.C2, latent_dim=config.embedding_dim).to(self.device)
        self.decoder = Decoder(latent_dim=config.embedding_dim, C2=config.C2, C1=config.C1).to(self.device)
        self.codebook = Codebook_v2(n_quantization=config.num_embeddings, latent_dim=config.embedding_dim, beta=config.beta).to(config.device)
        self.quant_conv = nn.Conv2d(config.embedding_dim, config.embedding_dim, kernel_size=1).to(config.device) # pq on a besoin de mélanger les canaux?
        self.post_quant_conv = nn.Conv2d(config.embedding_dim, config.embedding_dim, kernel_size=1).to(config.device)
        
    def forward(self, X):
        z = self.encoder(X)
        z_quant_conv = self.quant_conv(z)
        z_q, codebook_indices, q_loss = self.codebook(z_quant_conv)
        z_post_quant_conv = self.post_quant_conv(z_q)
        z_decoded = self.decoder(z_post_quant_conv)
        return z_decoded, codebook_indices, q_loss



    def encode(self, X):
        z = self.encoder(X)
        quant_z = self.quant_conv(z)
        zq, codebook_indices, q_loss = self.codebook(quant_z)
        return zq, codebook_indices, q_loss


    def decode(self, zq):
        post_quant_zq = self.post_quant_conv(zq)
        out = self.decoder(post_quant_zq)
        return out


    @staticmethod
    def adopt_weight(disc_factor, i, threshold, value=0.):
        if i < threshold:
            disc_factor = value
        return disc_factor

    def calculate_lambda(self, perceptual_loss, gan_loss):
        last_layer = self.decoder.conv_out
        last_layer_weight = last_layer.weight
        perceptual_loss_grads = torch.autograd.grad(perceptual_loss, last_layer_weight, retain_graph=True)[0]
        gan_loss_grads = torch.autograd.grad(gan_loss, last_layer_weight, retain_graph=True)[0]

        lbd = torch.norm(perceptual_loss_grads) / (torch.norm(gan_loss_grads) + 1e-4)
        lbd = torch.clamp(lbd, 0, 1e4).detach()
        return 0.8 * lbd

    def load_checkpoint(self, path):
        self.load_sate_dict(torch.load(path)['model_state_dict'])
