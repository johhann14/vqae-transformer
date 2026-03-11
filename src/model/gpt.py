import torch
from torch import nn

from src.model.modules import Block



class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.block_size= config.block_size
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        #(1, T, n_embedding)
        self.pos_embedding = nn.Parameter(torch.zeros(1, config.block_size, config.embedding_dim))
        # at first dont take into account the position 
        self.drop = nn.Dropout(config.embd_pdrop)

        #transformers
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)]) #unroll list
        # (B, T, C)
        #decoder 
        self.ln_out = nn.LayerNorm(config.embedding_dim)
        self.head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        #(B, T, |V|)
        self.apply(self._init_weights) # recursive function that goes to every module

    def get_block_size(self):
        return self.block_size

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0., std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)


    def forward(self, idx, embedding=None):
        #idx in [0, |V| -1]
        # (B, T) (T: idx)
        token_embedding = self.token_embedding(idx) #(B, T, n_embedding)

        if embedding is not None: #generation case
            token_embedding = torch.cat((embedding, token_embedding), dim=1) # (B, T+1, n_embedding)

        t = token_embedding.shape[1] #sequence length
        assert t <= self.block_size, "Cannot forward, model block size is exhausted."
        #print(token_embedding.shape)
        #print(self.token_embedding)
        position_embedding = self.pos_embedding[:, :t, :] # (1,t, n_embedding)
        #print(position_embedding.shape)
        x = self.drop(token_embedding + position_embedding)
        x = self.blocks(x)
        x = self.ln_out(x)
        logits = self.head(x)

        return logits, None