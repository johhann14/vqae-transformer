from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

import torch
import torchvision 
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


from torchvision import transforms

def partition_celebaA(celeba_dir):
    img_dir = Path(celeba_dir) / "img_align_celeba"
    partition_file = Path(celeba_dir) / "list_eval_partition.txt"
    d = {'train': [], 'val': [], 'test': []}
    with partition_file.open("r") as f:
        for line in f:
            line_list = line.strip().split()
            file_name = line_list[0]
            file_split = int(line_list[1])
            file_path = img_dir / file_name
            if file_split == 0:
                d['train'].append(file_path)
            elif file_split == 1:
                d['val'].append(file_path)
            elif file_split == 2:
                d['test'].append(file_path)
    return d


class CelebAImages(Dataset):
    def __init__(self, img_paths, transform=None):
        self.img_paths = img_paths
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        image = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image
    

    
tf = transforms.Compose([transforms.CenterCrop(178),
                         transforms.Resize((64,64)),
                        transforms.ToTensor()])#,
                        #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])



def build_loader(config):
    d = partition_celebaA(config.dir_path)
    if config.size is not None:
        ds = CelebAImages(d[config.split][:config.size], transform=tf)
    else:
        ds = CelebAImages(d[config.split], transform=tf)

    loader = DataLoader(dataset=ds, batch_size=config.batch_size, shuffle=config.shuffle, num_workers=config.num_workers, persistent_workers=config.persistent_workers, pin_memory=config.pin_memory)
    print(f"Data {config.split} loaded")
    return loader


