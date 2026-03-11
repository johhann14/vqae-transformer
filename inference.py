import argparse
import yaml
import json
import torch
from pathlib import Path
from datetime import datetime
from torchvision.utils import make_grid, save_image

from src.data.data import build_loader
from src.utils.configs import DataConfig
from src.utils.utils import export_reconstructions
from src.utils.loaders import load_transformer, load_vqgan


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


def run_vqgan_inference(cfg: dict):
    test_loader = build_loader(DataConfig(**cfg["data"]["test"]))
    x = next(iter(test_loader)).to(cfg["device"])
    outputs = {}

    with torch.inference_mode():
        for run in cfg["runs"]:
            print(f"VQGAN vocab_size={run['vocab_size']}")
            model = load_vqgan(Path(run["path"]))
            out, _, _ = model(x)
            outputs[str(run["vocab_size"])] = out
            del model
            torch.cuda.empty_cache()

    export_reconstructions(cfg["output_dir"], x, **outputs)


def run_transformer_inference(cfg: dict):
    test_loader = build_loader(DataConfig(**cfg["data"]["test"]))
    x = next(iter(test_loader))
    B = x.shape[0]
    output_dir = Path(cfg["output_dir"])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    with torch.inference_mode():
        for run in cfg["runs"]:
            print(f"Transformer vocab_size={run['vocab_size']}")
            model = load_transformer(run["transformer_path"], run["vqgan_path"])
            X = torch.zeros((B, 1), dtype=torch.long, device=cfg["device"])
            indices = model.sample(X, None, 16 * 16 - 1, 1.0, run["k"])
            imgs = model.decode_indices(indices, 16, 16)

            subdir = output_dir / str(run["vocab_size"])
            subdir.mkdir(parents=True, exist_ok=True)
            grid = make_grid(imgs[:cfg["max_imgs"]], nrow=cfg["nrow"])
            save_image(grid, subdir / f"top_k{run['k']}_{timestamp}.png")

            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp",    required=True, help="Path to experiment YAML")
    parser.add_argument("--run",    default=None,  help="Single run id (default: all)")
    parser.add_argument("--device", default=None,  help="cuda | cpu (auto-detected if absent)")
    args = parser.parse_args()

    cfg = load_config(args.exp, {"device": args.device})
    cfg["runs"] = filter_runs(cfg["runs"], args.run)
    print("Data config:")
    print(json.dumps(cfg["data"], indent=2))
    if cfg["mode"] == "vqae":
        run_vqgan_inference(cfg)
    elif cfg["mode"] == "transformer":
        run_transformer_inference(cfg)
    else:
        raise ValueError(f"Unknown mode: {cfg['mode']}")

    print("\nDone.")