# Temporal Dynamics of SAE Features in SDXL Turbo

Code for the thesis *"Interpretability of Diffusion Models via Sparse Autoencoders"*
(Богдан Колесников, 2026).

The project trains Sparse Autoencoders (SAE) on intermediate U-Net activations of
[SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo) and analyses the temporal
dynamics of the learned features across the 8 denoising steps.

---

## Repository structure

```
.
├── SAE/                        # Sparse Autoencoder implementation (Top-K, aux-k)
│   ├── sae.py
│   ├── sae_utils.py
│   └── dataset_iterator.py
│
├── SDLens/                     # Hook-based wrapper for HuggingFace diffusion pipelines
│   ├── hooked_sd_pipeline.py
│   └── hooked_scheduler.py
│
├── utils/
│   └── hooks.py                # add_feature, TimedHook, and other intervention helpers
│
├── notebook_0.ipynb            # Infrastructure check: pipeline, SAE hooks, single-prompt visualisation
├── notebook_1.ipynb            # Data collection: activation extraction (150 prompts × 8 steps → HDF5)
├── notebook_2.ipynb            # Feature analysis: temporal metrics, noise-driven filtering
├── notebook_3.ipynb            # Clustering: k-Means on shape-features, cluster visualisation
├── notebook_4.ipynb            # Causal interventions: timed feature steering, visual probing
│
├── compute_lpips.py            # Quantitative evaluation (LPIPS) for hypothesis H2
├── representatives.csv         # Per-cluster representative features (seed=42)
├── promts.txt                  # 150 MS-COCO-style prompts used as dataset
└── requirements.txt
```

## Monitored U-Net blocks

| Code | Full path |
|------|-----------|
| `down.2.1` | `unet.down_blocks.2.attentions.1` |
| `mid.0`    | `unet.mid_block.attentions.0`     |
| `up.0.0`   | `unet.up_blocks.0.attentions.0`   |
| `up.0.1`   | `unet.up_blocks.0.attentions.1`   |

## SAE configuration

- Architecture: Top-K autoencoder (k=10, hidden=5120, aux-k=256)
- Training: batch size 4096, lr=1e-4
- Input: residual stream difference `output − input` of each attention block,
  averaged over spatial positions

## Reproducing

```bash
pip install -r requirements.txt

# 1. Collect activations
jupyter nbconvert --to notebook --execute notebook_0.ipynb

# 2. Train SAEs (one per block)
jupyter nbconvert --to notebook --execute notebook_1.ipynb

# 3. Analyse temporal profiles and cluster features
jupyter nbconvert --to notebook --execute notebook_2.ipynb

# 4. Qualitative interventions
jupyter nbconvert --to notebook --execute notebook_3.ipynb

# 5. Quantitative LPIPS evaluation (hypothesis H2)
python compute_lpips.py
```

> **Note:** SAE checkpoints (~200 MB) and the raw activations dataset (~76 MB) are not
> tracked in git. After training you will find them under `checkpoints/` and
> `dynamics_data_150prompts_8steps.h5` respectively.

## Key results

Three temporal clusters were identified across all four blocks:

| Cluster | Profile | Peak step |
|---------|---------|-----------|
| 0 | Wide late activation | ~5.3 |
| 1 | Early sharp peak    | ~1.5 |
| 2 | Delayed narrow peak | ~3.7 |

Causal interventions (LPIPS, VGG) confirm hypothesis H2: the effectiveness of a
time-windowed feature steering correlates with the feature's activation peak —
cluster 1 (early peak) responds strongest to early-step interventions
(mid/early ratio = 0.627 vs 0.673–0.674 for clusters 0 and 2).

## License

MIT
