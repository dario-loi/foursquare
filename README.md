# Next-POI Recommendation: PyTorch Lightning Reproduction of HMT-RN & GRN

<p align="center">
  <img src="assets/architecture.webp" alt="Hierarchical Graph Recurrent Network architecture: embeddings for the last visited place, user, and five coarser geohash levels (G@2 to G@6) feed into a GRN block with spatial and temporal graph attention, followed by feed-forward heads predicting the next place at each level." width="100%">
</p>

An end-to-end **PyTorch Lightning** reproduction of [*Hierarchical Multi-Task Graph Recurrent Network for Next POI Recommendation* (SIGIR 2022)](https://bhooi.github.io/papers/hmt_sigir22.pdf), trained and evaluated on the Foursquare check-in dataset.

This implementation reproduces both **HMT-RN** and **GRN** and beats the numbers reported in the original paper across every metric, including **+2.3% Top-1** and **+13.7% Top-20** accuracy for GRN. A full write-up is in [`report/report.pdf`](report/report.pdf).

## Results

Test-set evaluation on the preprocessed Foursquare dataset (chronological 80/20 split, `4,455` POIs). Bold marks the best result per column.

| Model | Source | Top-1 | Top-5 | Top-10 | Top-20 | MRR |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| HMT-RN | [SIGIR 2022 paper](https://bhooi.github.io/papers/hmt_sigir22.pdf) | 0.143 | 0.267 | 0.321 | 0.378 | 0.205 |
| GRN | [SIGIR 2022 paper](https://bhooi.github.io/papers/hmt_sigir22.pdf) | 0.145 | 0.278 | 0.339 | 0.403 | 0.212 |
| **HMT-RN (ours)** | This repo | 0.161 | 0.333 | 0.410 | 0.486 | 0.246 |
| **GRN (ours)** | This repo | **0.168** | **0.361** | **0.435** | **0.540** | **0.262** |

## Repository Structure

```text
.
├── assets/architecture.webp   # Model diagram (GRN with spatial & temporal graph attention)
├── download_data.sh           # Downloads the Foursquare dataset archive via gdown
├── explore.py                 # Dataset exploration script
├── train.ipynb                # End-to-end preprocessing, graph construction, training, and evaluation
├── requirements.txt           # Pinned Python dependencies (compiled with uv)
├── report/                    # LaTeX source, training curves, and compiled report.pdf
└── presentation.pptm          # Project slides
```

## Quick Start

### 1. Set up the environment

```bash
git clone https://github.com/dario-loi/foursquare.git
cd foursquare

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the dataset

This project uses Dataset 2 from the [Foursquare check-in dataset](https://sites.google.com/site/yangdingqi/home/foursquare-dataset). Run:

```bash
bash download_data.sh
```

Preprocessing matches the paper exactly:
- Keep users with 20 to 50 visits.
- Drop POIs visited by fewer than 10 users.
- Sort check-ins chronologically and split 80% train / 20% test.

This reduces the dataset from `3,680,126` to `4,455` POIs, matching Table 1 of our report and the original paper.

### 3. Explore and train

- Run `python explore.py` to inspect the raw check-in data.
- Open and run `train.ipynb` to build the spatial and temporal graphs, tune batch size and learning rate with PyTorch Lightning, train both HMT-RN and GRN (up to 200 epochs with early stopping and Weights & Biases logging), and reproduce the test metrics above.

## Implementation Notes

- **Framework:** PyTorch Lightning 2.2 with `WandbLogger` for experiment tracking.
- **Weight initialization:** Kaiming initialization (not specified in the original paper) helped stabilize training.
- **Tuning:** Uses Lightning's `tuner.scale_batch_size` and `tuner.lr_find` (sweeping `5e-5` to `1e-3`).
- **Key hyperparameters:** Hidden dimension `1024`, dropout `0.9`, batch size `2048` (HMT-RN / LSTM) and `128` (GRN).

## Authors & Reference

M.S. project at Sapienza University of Rome by **Dario Loi**, **Elena Muià**, and **Martina Doku**.

- Original paper: *Hierarchical Multi-Task Graph Recurrent Network for Next POI Recommendation* (SIGIR 2022). [PDF](https://bhooi.github.io/papers/hmt_sigir22.pdf)
- Written report: [`report/report.pdf`](report/report.pdf)
- Project page: [dario-loi.github.io/projects/next-poi-gnn](https://dario-loi.github.io/projects/next-poi-gnn/)
