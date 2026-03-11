from pathlib import Path
from datetime import datetime
import json
import os
import torch
import math
import matplotlib.pyplot as plt
from src.model.vqgan import VQGAN
from src.utils.configs import VQGANConfig, GPTConfig

def json_to_dict(path):
    with open(path) as f:
        data = json.load(f)
    return data

def load_vqgan(exp_dir):
    if exp_dir is None:
        print(f"No vqgan exp dir was given")
        return None
    config_path = Path(exp_dir) / "config.json"
    config = VQGANConfig(**json_to_dict(config_path))

    artefact_dir = Path(exp_dir) / "artefacts"
    pts = list(artefact_dir.glob("*.pt"))

    model_state_dict = torch.load(pts[0], map_location=config.device)
    model = VQGAN(config)
    model.load_state_dict(model_state_dict)
    model = model.eval()
    return model

def load_transformer(exp_dir, path):
    from src.model.transformer import VQGANTransformer

    config_path = Path(exp_dir) / "config.json"
    config = GPTConfig(**json_to_dict(config_path))
    config.vqgan_path = path
    artefact_dir = Path(exp_dir) / "artefacts"
    pts = list(artefact_dir.glob("*.pt"))
    model_state_dict = torch.load(pts[0], map_location=config.device)['model']
    model = VQGANTransformer(config)
    model.load_state_dict(model_state_dict)
    model = model.to(config.device)
    model = model.eval()
    print("TRANSFORMER LOADED")
    return model


