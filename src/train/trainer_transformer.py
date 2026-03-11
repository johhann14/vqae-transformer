import torch
from tqdm import tqdm
from torch import nn
from torchvision.utils import save_image
from torchvision.utils import make_grid

import json
from src.model.transformer import VQGANTransformer
from src.utils.utils import prepare_training

class TrainTransformer():
    def __init__(self, gpt_config):
        self.vqtransformer = VQGANTransformer(gpt_config).to(gpt_config.device)
        self.optim = self.configure_optimizers(gpt_config)
        self.device = gpt_config.device
        self.config = gpt_config
        print("Trainer init()")

    def configure_optimizers(self, config):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, )
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.vqtransformer.transformer.named_modules():
            for pn, p in m.named_parameters():
                fpn = '%s.%s' % (mn, pn) if mn else pn # full param name
                # random note: because named_modules and named_parameters are recursive
                # we will see the same tensors p many many times. but doing it this way
                # allows us to know which parent module any tensor p belongs to...
                if pn.endswith('bias'):
                    # all biases will not be decayed
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    # weights of whitelist modules will be weight decayed
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    # weights of blacklist modules will NOT be weight decayed
                    no_decay.add(fpn)
        no_decay.add("pos_embedding")
        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.vqtransformer.transformer.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params), )
        assert len(param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                    % (str(param_dict.keys() - union_params), )

        # create the pytorch optimizer object
        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": config.weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(optim_groups, lr=config.lr, betas=config.betas)
        return optimizer


    def train(self, epochs, train_loader, val_loader):
        print(f"Training Start!")
        self.exp_dir = prepare_training(exp_name="transformer", config=self.config)
        for epoch in range(epochs):
            train_loss = self.epoch_optimization(train_loader, epoch, epochs)
            val_loss = self.epoch_validation(val_loader, epoch, epochs)

            self.save_metrics(train_loss, epoch, "train")
            self.save_metrics(val_loss, epoch, "val")
            if (epoch+1)%10==0:
                self.save_model(epoch)
        self.export_model(epochs)

    def epoch_optimization(self, loader, epoch, total_epochs):
        self.vqtransformer.train()
        pbar = tqdm(loader, desc=f"Train Epoch {epoch+1}/ {total_epochs}", colour="red")
        running_loss = 0
        n = 0
        for imgs in pbar:
            self.optim.zero_grad()
            imgs = imgs.to(self.device)
            logits, targets = self.vqtransformer(imgs)
            # flatten -> (B*T, |V|) and (B*T)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

            loss.backward()
            self.optim.step()
            running_loss += loss.item()
            n+=1
            pbar.set_postfix({"Loss": {running_loss / n}})   

        # sample
        if (epoch+1) % 10== 0:
            torch.manual_seed(42) 
            tmp = next(iter(loader))
            B = tmp.shape[0] 
            X = torch.zeros((B,1), dtype=torch.long, device=self.device)

            generated_indices = self.vqtransformer.sample(
                X,
                None,
                16*16 -1,
                1.0,
                self.config.k
            )
            print("shape generated indices", generated_indices.shape)
            imgs_gen = self.vqtransformer.decode_indices(generated_indices, 16, 16)
            grid = make_grid(imgs_gen[:20], nrow=5)
            save_image(grid, self.exp_dir / f"sample_epoch{epoch+1}_grid.png")
            #save_image(imgs_gen, self.exp_dir / f"train_sample_epoch{epoch+1}.png")
            for i, img in enumerate(imgs_gen[:20]):
                img_dir = self.exp_dir / f"sample_{i}"
                img_dir.mkdir(exist_ok=True)  
                save_image(img, img_dir / f"epoch_{epoch+1}.png")
            print(f"Sample saved at {self.exp_dir}")


        return {'loss': running_loss / n}

    @torch.no_grad()
    def epoch_validation(self, loader, epoch, total_epochs):
        self.vqtransformer.eval()
        pbar = tqdm(loader, desc=f"Val Epoch {epoch+1}/ {total_epochs}", colour="green")
        running_loss = 0
        n = 0
        for imgs in pbar:
            imgs = imgs.to(self.device)
            logits, targets = self.vqtransformer(imgs)
            # flatten -> (B*T, |V|) and (B*T)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

            running_loss += loss.item()
            n+=1
            pbar.set_postfix({"Loss": {running_loss / n}})   

        # sample

        return {'loss': running_loss / n}
    


    def save_model(self, epoch):
        ckpt_path = self.exp_dir / "checkpoints" / f"epoch_{epoch}.pt"
        checkpoint = {
            'model_state_dict': self.vqtransformer.state_dict(),
            'opt_state_dict': self.optim.state_dict(),
            'epoch': epoch
        }
        torch.save(checkpoint, ckpt_path)
        print(f"Checkpoint_{epoch+1}: Done!")

    def export_model(self, n_epochs):
        artefact_path = self.exp_dir / "artefacts" / f"final_{n_epochs}.pt"
        torch.save({'model': self.vqtransformer.state_dict(), 'optim': self.optim.state_dict()}, artefact_path)
        print(f"Export final model done !")

    def save_metrics(self, metrics, epoch, split):
        metrics_path = self.exp_dir / f"{split}_metrics.json"
        with open(metrics_path, "a") as f:
            json.dump(metrics, f, indent=2)
    