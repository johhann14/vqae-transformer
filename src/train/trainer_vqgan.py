import os
import json
import gc
from tqdm import tqdm
from datetime import datetime

import torch
import lpips
from torch import nn

from src.model.vqgan import VQGAN
from src.utils.utils import prepare_training

class TrainVQGGAN:
    def __init__(self, config):
        self.device = config.device
        self.vqgan = VQGAN(config).to(config.device)
        self.perceptual_loss = lpips.LPIPS(net='vgg').eval().to(config.device) # Can also set net = 'squeeze' or 'vgg'
        self.opt_vq, self.opt_disc = self.configure_optimizers(lr_vq=config.lr_vq)
        self.num_embeddings = config.num_embeddings
        self.embedding_dim = config.embedding_dim
        self.C1 = config.C1
        self.C2 = config.C2
        self.metrics = []
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.lr_vq = config.lr_vq
        self.config = config



    def configure_optimizers(self, lr_vq):    
        vq_parameters = list(self.vqgan.encoder.parameters()) + \
                        list(self.vqgan.decoder.parameters()) + \
                        list(self.vqgan.quant_conv.parameters()) + \
                        list(self.vqgan.post_quant_conv.parameters())
        opt_vq = torch.optim.Adam(vq_parameters, lr=lr_vq, eps=1e-08, betas=(0.5, 0.9))
        return opt_vq, None
    
    #                         list(self.vqgan.codebook.parameters()) +\

    def train(self, epochs, train_loader, val_loader):
        print(f"Training Start!")
        self.exp_dir = prepare_training(exp_name="vqgan", config=self.config)

        for epoch in range(epochs):
            show = ((epoch+1)%10==0)
            train_metrics = self.epoch_optimization(train_loader, False, epoch, epochs)
            val_metrics = self.epoch_validation(val_loader, False, epoch, epochs)

            self.save_metrics(train_metrics, epoch, "train")
            self.save_metrics(val_metrics, epoch, "val")
            if show:
                self.save_model(epoch=epoch+1)
        self.export_model(n_epochs=epochs)
        print(f"Training finished!")
    

    def epoch_optimization(self, loader, show, epoch, total_epochs):
        running_total_loss = 0 
        running_rec_loss = 0 # L1
        running_lpips_loss = 0 # lpips
        running_q_loss = 0
        running_perceptual_rec_loss = 0  #L1.mean + lpips.mean

        all_indices = []
        
        n = 0
        
        self.vqgan.train()
        pbar = tqdm(loader, desc=f"Train Epoch {epoch+1}/ {total_epochs}", colour="red")
        for data in pbar:
            
            imgs = data.to(self.device)
            imgs = 2 * imgs - 1
            
            decoded_imgs, codebook_indices, q_loss = self.vqgan(imgs)
            self.opt_vq.zero_grad()
            #with torch.no_grad():
            perceptual_loss = self.perceptual_loss(imgs, decoded_imgs) #lpips 
            
            rec_loss = torch.abs(imgs - decoded_imgs).mean() # L1
            lambda_l1 = 1.0
            lambda_lpips = 1
            lambda_q = 1

            lpips_loss = perceptual_loss.mean()
            perceptual_rec_loss = lambda_lpips * lpips_loss + lambda_l1 * rec_loss # lpips + L1
           # perceptual_rec_loss = perceptual_rec_loss
            vq_loss = 1 * perceptual_rec_loss + lambda_q * q_loss
            vq_loss.backward()#(retain_graph=True) #not freeing the memory of the graph 
            self.opt_vq.step()

            all_indices.append(codebook_indices.detach().cpu())
            
            running_total_loss += vq_loss.item()
            running_rec_loss += rec_loss.item()
            running_lpips_loss += lpips_loss.item()
            running_perceptual_rec_loss += perceptual_rec_loss.item()
            running_q_loss += q_loss.item()

    
            n+=1
            pbar.set_postfix({"total_loss": running_total_loss / n ,
            "rec_loss": running_rec_loss / n,
            "lpips_loss": running_lpips_loss/n,
            "q_loss" : running_q_loss / n
            })
    
        total_loss = running_total_loss/n
        rec_loss = running_rec_loss/n
        lpips_loss = running_lpips_loss/n
        perceptual_rec_loss = running_perceptual_rec_loss / n
        q_loss = running_q_loss / n
        perplexity = self.vqgan.codebook.compute_perplexity(all_indices, self.num_embeddings)
       
        pbar.set_postfix(
            {"total_loss": total_loss,
            "rec_loss": rec_loss,
            "lpips_loss": lpips_loss,
            "q_loss" : running_q_loss / n,
            "perplexity" : perplexity
            })
        print(f"perplexity: {perplexity}\n")
        return {
            'total_loss': total_loss,
            'rec_loss': rec_loss,
            'lpips_loss': lpips_loss,
            'perceptual_rec_loss': perceptual_rec_loss,
            'q_loss' : q_loss,
            'perplexity': perplexity
        }

    @torch.no_grad()
    def epoch_validation(self, loader, show, epoch, total_epochs):
        running_total_loss = 0 
        running_rec_loss = 0 # L1
        running_lpips_loss = 0 # lpips
        running_q_loss = 0
        running_perceptual_rec_loss = 0  #L1.mean + lpips.mean

        all_indices = []
        
        n = 0
        
        self.vqgan.eval()

        pbar = tqdm(loader, desc=f"Val Epoch {epoch+1}/ {total_epochs}", colour="green")
        for data in pbar:
            imgs = data.to(self.device)
            imgs = 2 * imgs - 1

            decoded_imgs, codebook_indices, q_loss = self.vqgan(imgs)
            #with torch.no_grad():
            perceptual_loss = self.perceptual_loss(imgs, decoded_imgs) #lpips 
            
            rec_loss = torch.abs(imgs - decoded_imgs).mean() # L1
            lambda_l1 = 1.0
            lambda_lpips = 1
            lambda_q = 1

            lpips_loss = perceptual_loss.mean()
            perceptual_rec_loss = lambda_lpips * lpips_loss + lambda_l1 * rec_loss # lpips + L1
        # perceptual_rec_loss = perceptual_rec_loss
            vq_loss = 1 * perceptual_rec_loss + lambda_q * q_loss

            all_indices.append(codebook_indices.detach().cpu())
            
            running_total_loss += vq_loss.item()
            running_rec_loss += rec_loss.item()
            running_lpips_loss += lpips_loss.item()
            running_perceptual_rec_loss += perceptual_rec_loss.item()
            running_q_loss += q_loss.item()

            n+=1
            pbar.set_postfix({"total_loss": running_total_loss / n ,
            "rec_loss": running_rec_loss / n,
            "lpips_loss": running_lpips_loss/n,
            "q_loss" : running_q_loss / n
            })


        
        total_loss = running_total_loss/n
        rec_loss = running_rec_loss/n
        lpips_loss = running_lpips_loss/n
        perceptual_rec_loss = running_perceptual_rec_loss / n
        q_loss = running_q_loss / n
        perplexity = self.vqgan.codebook.compute_perplexity(all_indices, self.num_embeddings)
    
        pbar.set_postfix(
            {"total_loss": total_loss,
            "rec_loss": rec_loss,
            "lpips_loss": lpips_loss,
            "q_loss" : running_q_loss / n,
            "perplexity" : perplexity
            })
        print(f"perplexity: {perplexity}")
        return {
            'total_loss': total_loss,
            'rec_loss': rec_loss,
            'lpips_loss': lpips_loss,
            'perceptual_rec_loss': perceptual_rec_loss,
            'q_loss' : q_loss,
            'perplexity': perplexity
        }

    # save dict with model state dict, opt state dict, epoch
    def save_model(self, epoch):
        ckpt_path = self.exp_dir / "checkpoints" / f"epoch_{epoch}.pt"
        checkpoint = {
            'model_state_dict': self.vqgan.state_dict(),
            'opt_vq_state_dict': self.opt_vq.state_dict(),
            'epoch': epoch
        }
        torch.save(checkpoint, ckpt_path)
        print(f"Checkpoint_{epoch+1}: Done!")    

    # save directly model_state_dict
    def export_model(self, n_epochs):
        artefact_path = self.exp_dir / "artefacts" / f"final_{n_epochs}.pt"
        torch.save(self.vqgan.state_dict(), artefact_path)
        print(f"Export final model done !")

    def save_metrics(self, metrics, epoch, split):
        metrics["epoch"] = epoch
        metrics_path = self.exp_dir / f"{split}_metrics.json"
        with open(metrics_path, 'a') as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved!")
        
        