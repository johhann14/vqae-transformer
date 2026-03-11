from pathlib import Path
from datetime import datetime
import json
import os
import torch
import math
import matplotlib.pyplot as plt
from src.model.vqgan import VQGAN
from src.utils.configs import VQGANConfig, GPTConfig
from src.model.transformer import VQGANTransformer
from torchvision.utils import save_image

def export_reconstructions(output_dir: str, x: torch.Tensor, **outputs):
    output_dir = Path(output_dir)

    for img_idx in range(x.shape[0]):  # 0 à 15
        img_dir = output_dir / f"img_{img_idx:03d}"
        img_dir.mkdir(parents=True, exist_ok=True)

        save_image(x[img_idx], img_dir / "original.png")

        for vocab_size, out in outputs.items():
            save_image(out[img_idx], img_dir / f"k{vocab_size}.png")

def prepare_training(exp_name, config):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    runs_dir = Path("runs/")
    runs_dir.mkdir(parents=True, exist_ok=True)

    exp_dir = runs_dir / f"{exp_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=False)

    artefacts_dir = exp_dir / "artefacts"
    artefacts_dir.mkdir(parents=True, exist_ok=True)

    checkpoints_dir = exp_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    if exp_name == "vqgan":
        config_d ={
            'num_embeddings': config.num_embeddings,
            'embedding_dim': config.embedding_dim,
            'C1': config.C1,
            'C2': config.C2,
            'beta': config.beta,
            'lr_vq': config.lr_vq,
            'device': config.device
            }
    elif exp_name =="transformer":
        config_d ={
            'vocab_size': config.vocab_size,
            'block_size': config.block_size,
            'n_layer': config.n_layer,
            'n_head': config.n_head,
            'embedding_dim': config.embedding_dim,
            'embd_pdrop': 0.1,
            'resid_pdrop': 0.1,
            'attn_pdrop': 0.,
            'n_unmasked': config.n_unmasked,
            'device': config.device
            }

    config_path = exp_dir/"config.json"
    with open(config_path, 'w') as f:
        json.dump(config_d, f, indent=2)

    return exp_dir

def json_to_dict(path):
    with open(path) as f:
        data = json.load(f)
    return data


def compare_tensors(t1, t2, name):
    t1 = t1.clamp(0,1)
    t2 = t2.clamp(0,1)
    n = t1.shape[0] + t2.shape[0]
    rows = math.ceil(n/6)
    fig, axes = plt.subplots(rows, 6, figsize=(8,8))
    if rows ==1:
        axes = axes.reshape(1,-1)
    for i in range(rows * 6):
        ax = axes[i//6, i%6]
        ax.axis('off')
        if i < n:
            j = i//2
            img = (t1[j] if i % 2==0 else t2[j]).detach().cpu().permute(1, 2, 0)
            ax.imshow(img)
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.05, hspace=0)
    plt.savefig(f"{name}.png")
    plt.show()
