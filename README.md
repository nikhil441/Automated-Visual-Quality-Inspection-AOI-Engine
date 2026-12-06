# Automated Visual Quality Inspection (AOI) Engine: A Multi-Paradigm Benchmarking Study

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-CPU%20Baseline-green.svg)
![Gradio](https://img.shields.io/badge/Gradio-Interactive%20Dashboard-orange.svg)

High-speed manufacturing lines inspect thousands of components per hour. Missing a surface defect triggers costly warranty recalls, while false alarms scrap good inventory. 

This project pits **three distinct AI paradigms**—Classical Machine Learning, a Custom PyTorch CNN built from scratch via hypothesis-driven iteration, and ImageNet Transfer Learning—against each other on the exact same stratified industrial dataset to answer a real production engineering question:

> *Do we actually need a heavy 90 MB Deep Learning backbone, or can a 1.5 MB Custom CNN (or a 0.22 MB XGBoost model on a CPU) meet accuracy and latency SLAs at a fraction of the compute cost?*

---

## Live Interactive Dashboard (Gradio)

<!-- Replace with a 20-30 second GIF/screenshot of your Gradio Model Arena & Pareto Simulator -->
![Gradio AOI Dashboard Demo](assets/gradio_demo.gif)

The notebook includes a built-in **Gradio Blocks** web application with two interactive tabs:
1. **Live Defect Inspector (Model Arena):** Upload any steel surface image (or click pre-loaded held-out Test samples) to compare any two models side-by-side—displaying top-3 class probabilities, real-time inference latency, and **explainability overlays** (HOG edge maps for Classical ML vs. native PyTorch **Grad-CAM** heatmaps for CNNs).
2. **Hardware SLA & Pareto Simulator:** Drag sliders for **Max Model Size (MB)** and **Max Inference Latency (ms/img)** to dynamically filter the Pareto frontier and identify the optimal architecture for your factory's hardware constraints.

---

## Master Multi-Paradigm Benchmark Matrix

All 10 models were trained and evaluated on the exact same **70% Train (1,260) / 15% Validation (270) / 15% Test (270)** stratified split (`seed=42`). GPU timings were synchronized via `torch.cuda.synchronize()` on a Tesla T4 GPU.

| Tier | Model Architecture | Val Macro F1 | Test Macro F1 | Inference (ms/img) | Model Size (MB) | Hardware |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 3: Transfer Learning** | **ResNet50 (Fine-Tuned)** | 1.0000 | **1.0000** | 5.84 | 90.03 | GPU (T4) |
| **Tier 3: Transfer Learning** | **MobileNetV2 (Fine-Tuned)** | 1.0000 | **0.9926** | 4.20 | 8.75 | GPU (T4) |
| **Tier 3: Transfer Learning** | MobileNetV2 (Frozen) | 0.9963 | 0.9889 | 4.64 | 8.75 | GPU (T4) |
| **Tier 3: Transfer Learning** | ResNet50 (Frozen) | 0.9926 | 0.9889 | 5.91 | 90.03 | GPU (T4) |
| **Tier 2: Custom CNN** | **Custom CNN v3 (4-Block + Aug + CosineLR)** | 0.9889 | **0.9853** | **2.49** | **1.51** | GPU (T4) |
| **Tier 2: Custom CNN** | Custom CNN v2 (BN + GAP + Dropout) | 0.9815 | 0.9703 | 3.04 | 0.37 | GPU (T4) |
| **Tier 2: Custom CNN** | Custom CNN v1 (Naive Baseline) | 0.9630 | 0.9521 | 2.29 | 32.37 | GPU (T4) |
| **Tier 1: Classical ML** | **XGBoost (HOG + LBP + Stats)** | 0.9553 | **0.9291** | 17.42 | **0.22** | CPU |
| **Tier 1: Classical ML** | SVM (RBF Kernel) | 0.9480 | 0.9258 | 18.87 | 13.56 | CPU |
| **Tier 1: Classical ML** | Random Forest | 0.9515 | 0.9250 | 17.63 | 1.15 | CPU |

<!-- Replace with your Phase 5 Pareto Frontier & Ranked Bar Chart image -->
![Pareto Frontier Analysis](assets/pareto_frontier.png)

---

## Methodology & Engineering Trade-Offs

### 1. Tier 1 — Classical Machine Learning (CPU Baseline)
Before escalating to deep learning, we established a fast, interpretable CPU baseline by extracting **1,795 handcrafted computer vision features** per `128x128` grayscale image:
* **HOG (Histogram of Oriented Gradients):** Captures directional edges (`scratches`, `crazing`).
* **LBP (Local Binary Patterns):** Captures fine surface micro-textures (`pitted_surface`, `rolled-in_scale`).
* **Global Intensity Statistics:** Captures brightness and contrast distributions (`patches`, `inclusion`).
* **Result:** `XGBoost` achieved **0.9291 Test Macro F1** at **0.22 MB** and **17.42 ms/img** (including feature extraction)—beating a 50 ms conveyor-belt SLA with zero GPU infrastructure.

### 2. Tier 2 — Custom PyTorch CNN (Hypothesis-Driven Iteration)
Rather than using a predefined checklist, every architectural upgrade was driven strictly by **Validation Set error analysis** (keeping the Test set completely untouched):

* **Iteration 1 (`v1` Naive Baseline):** 3 Conv blocks → `Flatten()` → `Linear(32768, 256)`.
  * *Diagnosis:* Hit **0.9521 Test F1**, but **99% of its 8.48M parameters (32.37 MB)** were trapped in the `Flatten → Dense` head, causing spatial memorization and recall drops on `patches` (0.9111) and `scratches` (0.9333).
* **Iteration 2 (`v2` Architectural Regularization):** Added **Batch Normalization**, replaced `Flatten()` with **Global Average Pooling (`AdaptiveAvgPool2d`)**, and added **Dropout (0.3)**—keeping data augmentation OFF to isolate architectural impact.
  * *Diagnosis:* Slashed parameters by **98.9%** (`8.48M → 94.5K`, **0.37 MB**) while jumping to **0.9703 Test F1**. Validation confusion narrowed to a single pair: 4 `scratches` misclassified as `inclusion`.
* **Iteration 3 (`v3` Receptive Field + Augmentation + Cosine LR):** Added a **4th Conv block (256 channels)** to expand the spatial receptive field for long linear scratches, introduced industrial flips/contrast jitter, and trained for 30 epochs with `CosineAnnealingLR`.
  * *Diagnosis:* Reached **0.9889 Val F1** (only 3 errors out of 270) and **0.9853 Test F1** at **1.51 MB** and **2.49 ms/img**.
* **Grad-CAM Explainability & Stopping Decision:** Native PyTorch Grad-CAM hooks on the final convolutional layer (`features[12]`) confirmed that all 3 remaining validation errors focused directly on ambiguous, thick linear steel imperfections (borderline `scratches` vs. `inclusion`) rather than background lighting. Stopping at `v3` prevented overfitting to 3 borderline validation samples.

<!-- Replace with your Phase 3 Grad-CAM Error Inspection image -->
![Custom CNN v3 Grad-CAM Inspection](assets/gradcam_errors.png)

### 3. Tier 3 — Transfer Learning (`MobileNetV2` vs. `ResNet50`)
Evaluated `IMAGENET1K_V2` pre-trained backbones (`224x224` ImageNet-normalized inputs) under two regimes:
* **Frozen Feature Extraction (`lr=1e-3`):** Both `MobileNetV2` and `ResNet50` achieved **0.9889 Test F1**, proving natural-image edge/texture filters transfer effectively to metallic defects.
* **Partial Fine-Tuning (`lr=1e-4` + Cosine LR):** Unfreezing top blocks (`features[14:]` for MobileNetV2, `layer4` for ResNet50) with a 10x lower learning rate avoided catastrophic forgetting—pushing `MobileNetV2` to **0.9926 Test F1** and `ResNet50` to a perfect **1.0000 Test F1** (0/270 test errors).

---

## Production Architecture Recommendations

There is no single "best" model—only the **Pareto-optimal** model for a given hardware budget:

| Deployment Environment | Recommended Model | Test Macro F1 | Latency | Footprint | Justification |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cloud Secondary Audit Server** | **ResNet50 (Fine-Tuned)** | **1.0000** | 5.84 ms (GPU) | 90.03 MB | Zero missed defects on held-out test data; ideal for high-stakes QA where cloud GPU memory is abundant. |
| **Standard Factory Edge Camera** | **MobileNetV2 (Fine-Tuned)** | **0.9926** | 4.20 ms (GPU) | 8.75 MB | Best overall trade-off: retains 99.3% F1 at **10.3x smaller footprint** than ResNet50. |
| **Ultra-Constrained Embedded Edge** | **Custom CNN v3 (Scratch)** | **0.9853** | **2.49 ms (GPU)** | **1.51 MB** | Fastest DL inference and **60x smaller** than ResNet50; ideal for low-memory IoT/Jetson boards. |
| **Legacy CPU-Only Hardware** | **XGBoost (HOG + LBP)** | **0.9291** | 17.42 ms (CPU) | **0.22 MB** | Zero GPU infrastructure required; runs under 20 ms on standard factory CPUs. |

---

## How to Run

1. Open the notebook (`AOI_Multi_Paradigm_Benchmark.ipynb`) in **Google Colab**.
2. Enable GPU acceleration: **Runtime → Change runtime type → T4 GPU**.
3. Run all cells sequentially. The notebook automatically downloads the dataset via `kagglehub`, trains all 3 tiers, generates the Grad-CAM and Pareto visualizations, and launches the interactive **Gradio** dashboard with a public `*.gradio.live` share link.

---

## Dataset & Credits

* **Dataset:** **NEU Surface Defect Database** (1,800 grayscale-style RGB images, `200x200` resolution, 300 images per class across `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`).
* **Original Authors:** Kechen Song and Yunhui Yan, Northeastern University (NEU), China.
* **Kaggle Mirror:** Accessed programmatically via `kagglehub` from [Kaustubh Dikshit's Kaggle upload](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database).