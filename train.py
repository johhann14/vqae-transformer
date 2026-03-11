import argparse
import yaml
import torch
import json

from src.data.data import build_loader
from src.train.trainer_vqgan import TrainVQGGAN
from src.train.trainer_transformer import TrainTransformer
from src.utils.configs import DataConfig, VQGANConfig, GPTConfig


def load_config(exp_path: str, overrides: dict) -> dict:
    with open(exp_path) as f:
        cfg = yaml.safe_load(f)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if not cfg.get("device"):
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


def filter_runs(runs: list, run_id: str | None) -> list:
    if run_id is None:
        return runs
    matches = [r for r in runs if str(r["id"]) == run_id]
    if not matches:
        raise ValueError(f"Run '{run_id}' not found. Available: {[str(r['id']) for r in runs]}")
    return matches


def train_vqae(cfg: dict):
    m = cfg["model"]
    train_loader = build_loader(DataConfig(**cfg["data"]["train"]))
    val_loader = build_loader(DataConfig(**cfg["data"]["val"]))

    for run in cfg["runs"]:
        print(f"\n--- VQGAN | vocab_size={run['vocab_size']} ---")
        config = VQGANConfig(
            C1=m["c1"],
            C2=m["c2"],
            embedding_dim=m["latent_dim"],
            num_embeddings=run["vocab_size"],
            device=cfg["device"],
            lr_vq=m["lr_vq"],
            beta=m["beta"],
        )
        trainer = TrainVQGGAN(config)
        trainer.train(epochs=cfg["epochs"], train_loader=train_loader, val_loader=val_loader)
        del trainer
        torch.cuda.empty_cache()


def train_transformer(cfg: dict):
    m, t = cfg["model"], cfg["transformer"]
    train_loader = build_loader(DataConfig(**cfg["data"]["train"]))
    val_loader = build_loader(DataConfig(**cfg["data"]["val"]))

    for run in cfg["runs"]:
        print(f"\n--- Transformer | vocab_size={run['vocab_size']} ---")
        config = GPTConfig(
            vocab_size=run["vocab_size"],
            block_size=t["block_size"],
            n_layer=t["n_layer"],
            n_head=t["n_head"],
            embedding_dim=m["latent_dim"],
            embd_pdrop=t["embd_pdrop"],
            resid_pdrop=t["resid_pdrop"],
            attn_pdrop=t["attn_pdrop"],
            n_unmasked=t["n_unmasked"],
            device=cfg["device"],
            lr=t["lr"],
            betas=tuple(t["betas"]),
            weight_decay=t["weight_decay"],
            vqgan_path=run["vqgan_path"],
            k=run["k"],
        )
        trainer = TrainTransformer(config)
        trainer.train(epochs=cfg["epochs"], train_loader=train_loader, val_loader=val_loader)
        del trainer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help="Path to experiment YAML")
    parser.add_argument("--run", default=None, help="Single run id (default: all)")
    parser.add_argument("--device", default=None, help="cuda | cpu (auto-detected if absent)")
    parser.add_argument("--epochs", default=None, type=int)
    args = parser.parse_args()

    cfg = load_config(args.exp, {"device": args.device, "epochs": args.epochs})
    cfg["runs"] = filter_runs(cfg["runs"], args.run)
    print("Data config:")
    print(json.dumps(cfg["data"], indent=2))
    if cfg["mode"] == "vqae":
        train_vqae(cfg)
    elif cfg["mode"] == "transformer":
        train_transformer(cfg)
    else:
        raise ValueError(f"Unknown mode: {cfg['mode']}")

    print("\nDone.")