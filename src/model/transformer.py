import torch 
from torch import nn

from src.model.gpt import GPT
from src.utils.loaders import load_vqgan


class VQGANTransformer(nn.Module):
    def __init__(self, gpt_config):
        super().__init__()
        self.vqgan = load_vqgan(gpt_config.vqgan_path)
        if self.vqgan is not None:
            self.vqgan = self.vqgan.to(gpt_config.device)
        self.transformer = GPT(gpt_config)
        self.device = gpt_config.device
    
    @torch.no_grad()
    def encode(self, X):
        zq, codebook_indices, _ = self.vqgan.encode(X)
        # zq de shape (bs, embedding_dim, h, w)
        # indices de shape (bswh,)
        codebook_indices = codebook_indices.view(zq.shape[0], -1) #(bs, h*w)
        return zq, codebook_indices

    @torch.no_grad()
    def decode_indices(self, codebook_indices, h, w):
        zq = self.vqgan.codebook.embedding(codebook_indices) # (bs, h*w, latent_dim)
        latent_dim = zq.shape[-1]
        zq = zq.reshape(zq.shape[0], h, w, latent_dim)
        zq = zq.permute(0, 3, 1, 2) # B C H W
        img = self.vqgan.decode(zq)
        return img



    def forward(self, X, sos=0):
        _, indices = self.encode(X)
        # starting token
        sos_tokens = torch.ones((X.shape[0], 1)) * sos
        sos_tokens = sos_tokens.long().to(self.device)

        # [1,0,0, ...., 1] mask where to change the tokens to induce noise
        mask = torch.bernoulli(0.5 * torch.ones(indices.shape, device=indices.device))
        mask = mask.to(dtype=torch.int64)
        noise = torch.randint_like(indices, self.transformer.config.vocab_size)
        noisy_indices = mask * indices + (1 - mask) * noise
        # (B, 1)
        #(B, T+1)
        new_indices = torch.cat((sos_tokens, noisy_indices), dim=1)
        target = indices
        logits, _ = self.transformer(new_indices[..., :-1])

        return logits, target
        

    def top_k_logits(self, logits, k):
        val, idx = torch.topk(logits, k)
        out = logits.clone()
        # (B, T, |V|)
        thresh = val[..., [-1]]
        out[out < thresh] = -float("inf")
        # (B, T)
        return out
    
    @torch.no_grad()
    def sample(self, X, c, steps, temperature=1.0, top_k=100):
        print("BEGIN SAMPLE")
        self.transformer.eval()
        if c is not None:
            X = torch.cat((c, X), dim=1)
        #B, T+c.shape[1], 
        for k in range(steps):
            logits, _ = self.transformer(X) # B ,T+c.shape[1] ,|V|
            logits = logits[:, -1, :] / temperature # B, 1, |V|
            
            if top_k is not None:
                logits = self.top_k_logits(logits, top_k)

            probs = nn.functional.softmax(logits, dim=-1)

            new_token = torch.multinomial(probs, num_samples=1)
            #X (B, T+1)
            X = torch.cat((X, new_token), dim=1)

        if c is not None:
            X = X[:, c.shape[1]:] # B, T +steps
        self.transformer.train()
        print("END SAMPLE")
        return X



