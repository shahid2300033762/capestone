# RetinaGuard AI: Diabetic Retinopathy Detection & Severity Classification

> **AI-Based Diabetic Retinopathy Detection and Severity Classification Using Deep Learning and Explainable AI**

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)
![Grad-CAM](https://img.shields.io/badge/Grad--CAM-Explainable_AI-green.svg)

---

## 📖 1. Overview
**RetinaGuard AI** is an academic/research-grade deep learning system for automated detection and 5-stage severity classification of Diabetic Retinopathy (DR) from color retinal fundus images.

The system incorporates transfer learning with **EfficientNet-B0** (and **ResNet18** as an empirical baseline), training-set **Weighted Cross-Entropy Loss** for handling class imbalance, **PyTorch Grad-CAM** for visual explainability, and an interactive **Streamlit Web Application** for clinical/research demonstrations.

---

## 🎯 2. Objectives
- Classify color retinal fundus images into five clinical DR severity categories:
  - **0 → No DR**
  - **1 → Mild DR**
  - **2 → Moderate DR**
  - **3 → Severe DR**
  - **4 → Proliferative DR**
- Prevent data leakage by enforcing stratified splitting with strict set isolation (`train ∩ val ∩ test = ∅`).
- Provide explainability via Grad-CAM heatmaps overlaid on retinal fundus images.
- Present all metrics, confusion matrices, ROC curves, and prediction results dynamically from real execution artifacts without any hardcoded numbers.

---

## ✨ 3. Features
- **Configurable Environment**: Centralized `config.yaml` supporting Windows/Linux local dataset paths.
- **Automated Dataset Validation**: Checks for missing files, corrupted images, invalid labels, and outputs `outputs/dataset_report.json`.
- **Class Imbalance Strategy**: Balanced class weights computed strictly from training split data.
- **Early Stopping & LR Scheduling**: Monitors Validation Macro F1 score to prevent overfitting.
- **Grad-CAM Visual Explainability**: Overlays activation heatmaps on retinal images for interpretability.
- **Streamlit Web Dashboard**: Features Home, Predict, Model Performance, Dataset Report, Local Prediction History, and About pages.

---

## 📊 4. Dataset Information
The dataset source is the Kaggle APTOS 2019 Diabetic Retinopathy dataset.

### Class Label Mapping:
| Class ID | Severity Category | Description |
| :---: | :--- | :--- |
| **0** | **No DR** | No microaneurysms or retinal lesions detected |
| **1** | **Mild** | Microaneurysms only |
| **2** | **Moderate** | More than microaneurysms but less than severe |
| **3** | **Severe** | Substantial hemorrhages / venous beading |
| **4** | **Proliferative DR** | Neovascularization / vitreous hemorrhage |

### Class Distribution (Actual Dataset):
- **0 - No DR**: 1,805 (49.29%)
- **1 - Mild**: 370 (10.10%)
- **2 - Moderate**: 999 (27.28%)
- **3 - Severe**: 193 (5.27%)
- **4 - Proliferative DR**: 295 (8.06%)
- **Total**: **3,662 images** (224 × 224 pixels)

---

## 🛠️ 5. Technology Stack
- **Language**: Python 3.11
- **Deep Learning Framework**: PyTorch, Torchvision
- **Model Architectures**: EfficientNet-B0, ResNet18
- **Explainability**: PyTorch Grad-CAM (`pytorch_grad_cam`)
- **Data Processing**: Pandas, NumPy, Scikit-Learn
- **Visualization**: Matplotlib, Seaborn
- **Web Dashboard**: Streamlit

---

## 📁 6. Project Architecture
```
capestone/
│
├── config.yaml                     # Central configuration file
├── requirements.txt                # Python package dependencies
├── README.md                       # Complete documentation
├── .gitignore                      # Git exclusion rules
│
├── data/
│   └── splits/
│       ├── train.csv               # Stratified training split (70%)
│       ├── validation.csv          # Stratified validation split (15%)
│       └── test.csv                # Stratified test split (15%)
│
├── src/
│   ├── __init__.py
│   ├── config.py                   # PyYAML configuration loader
│   ├── utils.py                    # Seed, device, logger, JSON helpers
│   ├── dataset.py                  # PyTorch Dataset class
│   ├── preprocessing.py            # Augmentation & deterministic transforms
│   ├── validate_dataset.py         # Dataset validator & report generator
│   ├── eda.py                      # Exploratory Data Analysis module
│   ├── create_splits.py            # Stratified split generator with leakage check
│   ├── model.py                    # EfficientNet-B0 & ResNet18 model definitions
│   ├── train.py                    # Model training loop & checkpointing
│   ├── evaluate.py                 # Isolated test set evaluation & ROC/CM plots
│   ├── predict.py                  # Single-image prediction engine
│   └── gradcam.py                  # Grad-CAM heatmap generator
│
├── models/
│   ├── best_model.pth              # Saved PyTorch EfficientNet-B0 weights
│   ├── baseline_resnet18.pth       # Saved PyTorch ResNet18 baseline weights
│   └── model_metadata.json         # Architecture metadata & training summary
│
├── outputs/
│   ├── eda/                        # Class distribution & sample plots
│   ├── plots/                      # Loss, accuracy, F1 & ROC curves
│   ├── gradcam/                    # Saved Grad-CAM visualization samples
│   ├── dataset_report.json         # Dataset validation JSON summary
│   ├── training_history.csv        # Per-epoch training log
│   ├── test_metrics.json           # Final test evaluation metrics
│   ├── classification_report.csv   # Per-class precision, recall, F1
│   └── model_comparison.csv        # ResNet18 vs EfficientNet-B0 performance
│
├── app/
│   └── app.py                      # Streamlit Web Application
│
└── tests/
    ├── test_dataset.py             # Dataset unit tests
    ├── test_model.py               # Model tensor shape unit tests
    └── test_prediction.py          # Prediction & Grad-CAM unit tests
```

---

## 🚀 7. Installation & Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Validate Dataset
```bash
python -m src.validate_dataset
```

### Step 3: Run EDA
```bash
python -m src.eda
```

### Step 4: Generate Stratified Splits
```bash
python -m src.create_splits
```

### Step 5: Train Primary Model (EfficientNet-B0)
```bash
python -m src.train
```

### Step 6: Evaluate Model on Test Set
```bash
python -m src.evaluate
```

### Step 7: Launch Streamlit Web Application
```bash
streamlit run app/app.py
```

---

## 🧪 8. Automated Unit Testing
Run the test suite using `pytest`:
```bash
pytest tests/
```

---

## ⚠️ 9. Medical & Research Disclaimer
> **IMPORTANT:** This project is strictly an educational and research prototype. It is **NOT** a certified medical diagnostic device. Predictions generated by this system must **NOT** be used for clinical diagnosis, screening, or treatment decisions. Always consult a qualified ophthalmologist or healthcare professional for clinical evaluation.

---

## 💡 10. Future Improvements
- Multi-GPU parallel training support with PyTorch DistributedDataParallel (DDP).
- Higher resolution input support (e.g. 512×512) with EfficientNet-B4.
- Integration of clinical metadata (age, HbA1c levels, blood pressure) into multimodal classification heads.
