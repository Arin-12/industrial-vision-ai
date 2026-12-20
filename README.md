# ActiveVision — Industrial Vision AI & RL-Driven Visual Inspection

A research-oriented Computer Vision system combining **industrial anomaly detection** (`PaDiM`, `PatchCore`, `EfficientAD`) with **budget-aware Reinforcement Learning (PPO)** for active visual inspection under limited computational resources.

- **Research Question:** *Where should an inspection model look next to maximize defect detection accuracy while inspecting fewer image regions?*
- **Edge Deployment:** Exported to **OpenVINO IR** and served locally via a **FastAPI** backend and **Streamlit** dashboard on CPU (`Intel Core i5-13420H`).

---

## Key Results

### 1. Anomaly Detection Benchmark (`MVTec AD — metal_nut, 256×256`)

| Model | Backbone / Architecture | Image AUROC | Image F1 | Pixel AUROC | Pixel F1 | Train Time | GPU Latency (T4) | Local CPU Latency (OpenVINO) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PaDiM** | ResNet-18 (Gaussian) | 0.9409 | 0.8519 | 0.6864 | 0.0745 | 80.89s *(CPU)* | — | **66.4 ms** |
| **PatchCore** | WideResNet-50-2 (10% coreset) | **0.9932** | **0.9551** | **0.9866** | **0.7473** | **74.06s** | **30.16 ms (33.2 FPS)** | 407.3 ms |
| **EfficientAD** | Small (Student–Teacher + AE) | 0.8763 | 0.4370 | 0.6261 | 0.0114 | 2,362.45s | 244.49 ms (4.1 FPS) | 433.9 ms |

**Key Findings:**
- **Rotation invariance:** `metal_nut` test samples appear at arbitrary orientations. PatchCore's local patch memory bank achieved **10× higher Pixel F1** (`0.7473` vs `0.0745`) than PaDiM's spatially aligned Gaussians.
- **Training budget sensitivity:** EfficientAD underfitted at 15 epochs (~2,640 steps vs. the paper's 70,000-step schedule), highlighting the trade-off between memory-bank methods and distilled student–teacher training.
- **OpenVINO graph normalization:** Removed redundant external ImageNet normalization after verifying Anomalib's exported IR graph already embeds `PreProcessor` and `PostProcessor` operations.

---

### 2. ActiveVision RL Benchmark (`PPO` vs. Baselines on Unseen Test Set)

Using a custom `gymnasium.Env` (`src/env/inspection_env.py`) dividing each `metal_nut` image into a $4 \times 4$ patch grid (16 regions), a budget-aware **PPO** policy selects which patch to inspect next or chooses `STOP`.

![ActiveVision Quality vs Compute](experiments/results/activevision_quality_vs_compute.png)

| Patch Budget (of 16) | Random Acc | Fixed Scan Acc | **PPO (RL) Acc** | **PPO Recall** | Gain vs. Best Baseline |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2** | 0.571 | 0.514 | **0.629** | 0.594 | **+5.8%** |
| **4** (25% of image) | 0.686 | 0.629 | **0.829** | **0.812** | **+14.3%** (2× compute efficiency) |
| **6** | 0.714 | 0.714 | **0.800** | 0.781 | **+8.6%** |
| **8** | 0.829 | 0.857 | **0.886** | 0.875 | **+2.9%** |
| **12** | **0.943** | **0.943** | 0.800 | 0.781 | — *(convergence limit)* |

---

## Project Structure

```text
industrial-vision-ai/
├── api/main.py                       # FastAPI OpenVINO CPU inference service
├── dashboard/app.py                  # Streamlit side-by-side comparison dashboard
├── experiments/
│   ├── metal_nut_patch_scores.npz    # Precomputed 4x4 patch anomaly maps
│   └── results/                      # Saved benchmark plots
├── notebooks/                        # Colab training & export notebooks
│   ├── 01_dataset_exploration.ipynb
│   ├── 03_padim_experiments.ipynb
│   ├── 04_patchcore_experiments.ipynb
│   └── 05_efficientad_experiments.ipynb
├── src/
│   ├── env/inspection_env.py         # Custom Gymnasium active inspection env
│   ├── train_rl_benchmark.py         # PPO vs Random vs Fixed Scan benchmark
│   └── plot_results.py               # Quality vs Compute curve generator
└── .gitignore
```

## Quickstart (Local)
### 1. Run the ActiveVision RL Benchmark
```
pip install gymnasium stable-baselines3 matplotlib numpy
python -m src.train_rl_benchmark
python -m src.plot_results
```
### 2. Run the OpenVINO FastAPI + Streamlit App
```
# Terminal 1 — Backend
pip install fastapi uvicorn openvino opencv-python-headless requests python-multipart pillow
uvicorn api.main:app --reload

# Terminal 2 — Dashboard
pip install streamlit
streamlit run dashboard/app.py
```
