# Brain Tumor MRI Classification Using MobileNetV2

A deep learning project that classifies brain MRI scans into four categories using transfer learning with **MobileNetV2**. The model reaches **98.58% test accuracy** and missed **none** of the 754 tumour scans in the test set (none were predicted as healthy).

> **Disclaimer:** This is an educational project and is **not** a medical device. It must not be used for clinical diagnosis.

---

## Classes

| Class | Description |
|---|---|
| Glioma | Tumour in the brain's glial cells |
| Meningioma | Tumour of the meninges |
| Pituitary | Tumour of the pituitary gland |
| Healthy | No tumour |

## Dataset

- **Source:** [Brain Tumor MRI Scans](https://www.kaggle.com/datasets/rm1000/brain-tumor-mri-scans) by `rm1000` on Kaggle
- **Size:** 7,023 images across 4 classes (*healthy* is the largest class, so the dataset is mildly imbalanced)
- **Split (stratified, 70/15/15):**

| Set | Images |
|---|---|
| Train | 4,916 |
| Validation | 1,053 |
| Test | 1,054 |

The dataset is not included in this repository. Please download it from Kaggle.

## Method

1. **Preprocessing:** images resized to 224 × 224 and normalised with MobileNetV2's `preprocess_input`.
2. **Augmentation (training set only):** rotation (±15°), width/height shift (10%), zoom (15%), brightness (0.85–1.15) and horizontal flip.
3. **Phase 1, head training:** MobileNetV2 (ImageNet weights) is frozen. A new head is added: Global Average Pooling → Dropout (0.3) → Dense (4, softmax). Only 5,124 parameters are trained. Adam, learning rate 1e-3.
4. **Phase 2, fine-tuning:** the last 50 backbone layers are unfrozen (BatchNorm layers stay frozen) and trained at a lower learning rate of 3e-5.
5. **Training setup:** categorical cross-entropy with label smoothing (0.1), plus `ModelCheckpoint`, `EarlyStopping` (restores best weights) and `ReduceLROnPlateau` callbacks.
6. **Evaluation:** the best checkpoint by validation loss is evaluated once on the held-out test set.

## Results

Evaluated on the held-out test set (1,054 images):

| Metric | Value |
|---|---|
| Test accuracy | **98.58%** (95% CI approx. ±0.72) |
| Average sensitivity | 98.49% |
| Average specificity | 99.53% |
| Misclassified images | 15 / 1,054 |
| Tumours predicted as healthy | 0 / 754 |

### Per-class performance

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Glioma | 0.9875 | 0.9753 | 0.9814 | 243 |
| Healthy | 1.0000 | 1.0000 | 1.0000 | 300 |
| Meningioma | 0.9679 | 0.9757 | 0.9718 | 247 |
| Pituitary | 0.9849 | 0.9886 | 0.9868 | 264 |
| **Macro avg** | 0.9851 | 0.9849 | 0.9850 | 1,054 |

### Training curves and confusion matrix

![Training curves](training_curves.jpeg)

![Confusion matrix](confusion_matrix.jpeg)

## Getting Started

### Option 1: Run on Kaggle (recommended)

1. Open the notebook on Kaggle.
2. Click **Add Input** and search for `Brain Tumor MRI Scans` (by `rm1000`).
3. Attach the dataset, enable a GPU, and run all cells.

### Option 2: Run locally

```bash
# 1. Clone the repository
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset from Kaggle and set its path
export DATASET_PATH="/path/to/brain-tumor-mri-scans"   # Windows: set DATASET_PATH=...

# 4. Launch the notebook
jupyter notebook brain-tumor-mri-mobilenetv2.ipynb
```

The dataset folder should contain one sub-folder per class: `glioma/`, `healthy/`, `meningioma/`, `pituitary/`.

## Requirements

- Python 3.9+
- TensorFlow / Keras
- NumPy, Pandas
- Scikit-learn
- Matplotlib, Seaborn
- Pillow

A GPU is strongly recommended for training.

## Repository Structure

```
├── brain-tumor-mri-mobilenetv2.ipynb   # Main notebook
├── requirements.txt                    # Python dependencies
├── training_curves.png                 # Accuracy/loss plots
├── confusion_matrix.png                # Test-set confusion matrices
└── README.md
```

## Limitations and Future Work

- **Image-level split:** images were split randomly, not by patient. If one patient contributes several slices, near-identical images could appear in both train and test sets and inflate the score. No duplicate check was run.
- **Single run, single test set:** with 1,054 test images, small differences between runs are not meaningful.
- **No external validation:** all data comes from one dataset, so performance on scans from other scanners or hospitals is untested.
- **Possible extensions:** test-time augmentation, larger backbones (EfficientNet, DenseNet, ResNet) or ensembles, and Grad-CAM to check that the model focuses on the tumour region.

## References

- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
- Szegedy, C. et al. (2016). *Rethinking the Inception Architecture for Computer Vision.* CVPR (label smoothing).
- Dataset: Kaggle, [`rm1000/brain-tumor-mri-scans`](https://www.kaggle.com/datasets/rm1000/brain-tumor-mri-scans).

## License

This project is released under the MIT License. See `LICENSE` for details.

## Author

**Your Name**
[GitHub](https://github.com/YOUR-USERNAME) · [LinkedIn](https://www.linkedin.com/in/YOUR-PROFILE)
