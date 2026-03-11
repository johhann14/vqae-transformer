<img src="img_readme/archi.png" width="100%">

[Image Source](https://mlhonk.substack.com/p/14-vq-vae-vector-quantized-variational)

---

# VectorQuantization-AutoEncoder-Transformers

Disclaimer : A lot of the work was taken from existant works (papers, github...).
The references are in the report.


This work aims to study VQ-AutoEncoders-Transformer architectures, with a focus on the role of vector quantization. The implementation setup is heavily inspired by other works and available codebases. However, I did several adaptations and design choice. This work was made as part of a course assigment and also to deepen my understanding of modern architecture and machine learning in general.

---

## Installation

```bash
./setup
```

```bash
source .venv/bin/activate
```

## Dataset

<p align="center">
  <img src="img_readme/intro.png" width="500">
</p>

The dataset used in this project is [**Large-scale CelebFaces Attributes (CelebA) Dataset**](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html).


For computational constraints, every image is **resized to 64x64**.


Expected folder structure after extraction:

```text
data/
└── celeba/
    ├── img_align_celeba/
    ├── img_align_celeba.zip
    ├── list_attr_celeba.txt
    ├── list_bbox_celeba.txt
    └── list_eval_partition.txt
```


## Structure of the project

```text
project/
├── src/
│   ├── model/       # VQAE and Transformer model definitions
│   ├── train/       # Training logic
│   └── utils/       # Utility functions
│
├── config/          # YAML configs for each benchmark
│
├── scripts/
│   ├── train.sh
│   ├── inference.sh
│   ├── download_data.sh (@todo)
│   └── download_weights.sh (@todo)
├── data/
├── runs/            # Saved models, configs, metrics
├── reconstruction/  # VQAE reconstruction results
├── newsamples/      # Transformer generated samples
├── train.py
├── inference.py
├── setup.sh
├── requirements.txt
└── report_vqaetransformer_johann_ly.pdf
```

## Training

Configs are in `config/experiments/`. Each YAML is self-contained with all parameters.

### Key parameters

| Parameter | Description |
|---|---|
| `vocab_size` | Codebook size — the main variable studied |
| `epochs` | Number of training epochs |
| `device` | `cuda` or `cpu` |
| `vqgan_path` | Path to pretrained VQAE (transformer only) |
| `k` | Top-k sampling (transformer inference only) |

### Run the full benchmark

```bash
# Train all VQAE (vocab_size 32 → 512)
scripts/train.sh config/experiments/vqgan_benchmark.yaml

# Train all Transformers
scripts/train.sh config/experiments/transformer_benchmark.yaml
```

### Run a single experiment

```bash
# Train only vocab_size=128
scripts/train.sh config/experiments/vqgan_benchmark.yaml --run 128
```

# Inference

### VQAE Reconstruction

```bash
scripts/inference.sh config/experiments/vqae_inference.yaml
```

Results are saved in `reconstruction/` with one folder per image:

```text
reconstruction/
└── img_000/
    ├── original.png
    ├── k32.png
    ├── k64.png
    ├── k128.png
    ├── k256.png
    └── k512.png
```

### Transformer — Image Generation

```bash
scripts/inference.sh config/experiments/transformer_inference.yaml
```

Results are saved in `newsamples/` as image grids per codebook size:

```text
newsamples/
├── 32/
│   └── top_k5_20260311_151524.png
├── 64/
│   └── top_k10_20260311_151524.png
...
```

### Run inference for a single model

```bash
scripts/inference.sh config/experiments/vqae_inference.yaml --run 128
```

---

## Results

### Reconstruction — Impact of codebook size

### Reconstruction

<p align="center">
    <img src="img_readme/recons.png" width="50%">
</p>
### Generated Samples — Transformer

| k=32 | k=64 |
|---|---|
| ![32](img_readme/32.png) | ![64](img_readme/64.png) |

| k=128 | k=256 |
|---|---|
| ![128](img_readme/128.png) | ![256](img_readme/256.png) |

| k=512 |
|---|
| ![512](img_readme/512.png) |

---

## Further details

You can check the report to have further details about this work.
<p align="center">
    <img src="img_readme/sample_epoch100.png" width="70%">
</p>