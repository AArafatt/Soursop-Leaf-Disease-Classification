# Soursop Leaf Disease Classification

**AI Engineer Intern Take-Home Task — Indetechs Software Limited**

A CNN trained from scratch to classify six soursop leaf conditions using the SoursopBD dataset.

---

## Dataset

**SoursopBD** ([Mendeley](https://data.mendeley.com/datasets/hjrhrt5hs8/2)) — 3,838 images of soursop leaves collected across Kushtia and Dhaka, Bangladesh. Images are 1024×1024 JPG, split across six classes:

| Class | Images |
|---|---|
| Cutting Caterpillars | 631 |
| Cutting Weevils | 642 |
| Die Back | 652 |
| Healthy | 656 |
| White Fly | 636 |
| Yellow | 621 |

Class distribution is fairly balanced (~10% variance across classes).

---

## Approach

### Data Handling

- **Resize:** 1024×1024 → 224×224. Running 1024px images on a T4 with a batch size large enough to train stably would exhaust VRAM. 224×224 is the standard for CNN training and preserves enough texture and color detail to distinguish leaf conditions.
- **Split:** Stratified 70/15/15 (train/val/test) to keep class proportions consistent across all three sets.
- **Class imbalance:** Used `WeightedRandomSampler` to oversample underrepresented classes during training. This is cleaner than duplicating images and doesn't inflate the dataset size.

### Augmentation

Applied only to the training set — val and test get a clean resize + normalize:

- Random horizontal and vertical flips
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation, hue) — outdoor lighting conditions vary across images
- Random perspective distortion

Normalization uses ImageNet mean/std (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`). Even without pretrained weights this keeps activations in a stable range.

### Model — `SoursopCNN`

Built entirely from scratch — no pretrained weights, no `torchvision.models`.

4 convolutional blocks, each containing:
- Two Conv2d layers with 3×3 kernels and padding=1
- BatchNorm2d + ReLU after each conv
- MaxPool2d (2×2) to halve spatial dimensions
- Spatial Dropout (Dropout2d) to regularize feature maps

Channel progression: **3 → 32 → 64 → 128 → 256**

After the conv blocks, `AdaptiveAvgPool2d(4, 4)` brings spatial dims to a fixed 4×4 regardless of input size. The classifier head is:

```
Flatten → Linear(4096, 512) → ReLU → Dropout(0.5)
        → Linear(512, 128)  → ReLU → Dropout(0.3)
        → Linear(128, 6)
```

Total trainable parameters: **3,338,278**

### Training

- **Optimizer:** Adam, lr=1e-3, weight decay=1e-4 (L2 regularization)
- **LR Scheduler:** `ReduceLROnPlateau` — halves the learning rate if val loss doesn't improve for 3 epochs
- **Loss:** CrossEntropyLoss
- **Epochs:** 30
- **Batch size:** 32
- **Hardware:** Google Colab free tier, Tesla T4 (15.6 GB VRAM)
- Best checkpoint saved based on validation accuracy

---

## Results

| Metric | Value |
|---|---|
| Test Accuracy | **99.48%** |
| Test Loss | 0.0109 |
| Weighted F1 | 0.9948 |
| Weighted Precision | 0.9948 |
| Weighted Recall | 0.9948 |

Per-class breakdown:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Cutting Caterpillars | 1.00 | 1.00 | 1.00 |
| Cutting Weevils | 0.99 | 0.99 | 0.99 |
| Die Back | 1.00 | 1.00 | 1.00 |
| Healthy | 0.99 | 1.00 | 0.99 |
| White Fly | 0.99 | 0.98 | 0.98 |
| Yellow | 1.00 | 1.00 | 1.00 |

### Training Curves

Validation accuracy consistently matched or exceeded training accuracy throughout all 30 epochs. This is expected — training uses aggressive augmentation which makes the training objective harder than clean inference. No overfitting was observed: val loss decreased steadily and did not diverge from train loss.

---

## How to Run

1. Open `task.ipynb` in Google Colab
2. Mount your Google Drive and update `dataset_path` to point to the dataset location
3. Run all cells top to bottom

The notebook is self-contained. All dependencies (`torch`, `torchvision`, `sklearn`, `matplotlib`, `seaborn`) are available by default in Colab.

---

## Tools Used

- **PyTorch** — model, training loop, data loading
- **torchvision** — transforms and `ImageFolder` dataset utility
- **scikit-learn** — stratified splits, classification report, confusion matrix
- **matplotlib / seaborn** — visualizations
- **Claude (Anthropic)** — used for reviewing training results and checking overfitting diagnostics after training was complete
