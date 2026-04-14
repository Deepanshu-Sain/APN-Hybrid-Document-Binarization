# Adaptive Parameter Networks for Hybrid Document Image Binarization (APN-Bin)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Authors:** Deepanshu Sain, Sandeep, Divyansh, Vineet Narayan (NSUT, New Delhi)

Official PyTorch implementation of **APN-Bin**, a hybrid and explainable framework for document image binarization.  
The method bridges classical thresholding and deep learning to address parameter sensitivity in traditional methods and the "black-box" nature of CNN-based approaches.

---

## 📖 Overview

Document binarization is critical for OCR and archival preservation, especially for degraded historical documents.  
Traditional methods such as **Sauvola thresholding** are interpretable but rely on fixed parameters ($k$, $w$), while deep learning models treat binarization as a pixel classification task with limited interpretability.

### 💡 Our Approach (APN-Bin)

Instead of directly predicting binary masks, APN-Bin uses a lightweight **U-Net** to estimate spatially varying Sauvola parameters ($k$, $w$) for each pixel.  
The final binarization step remains grounded in classical image processing, ensuring interpretability and robustness.

---

## ✨ Key Features

- **Hybrid Architecture:** Combines U-Net feature learning with Sauvola thresholding  
- **Explainability:** Generates interpretable parameter maps instead of opaque predictions  
- **End-to-End Training:** Differentiable approximation enables full pipeline optimization  
- **Imbalance-Aware Loss:** Soft F-measure loss handles foreground–background imbalance  

---

## 📊 Results

Evaluated on **DIBCO 2017 & 2018**, APN-Bin demonstrates strong robustness to degradations such as uneven illumination and ink bleed-through.

| Method | F-Measure | PSNR (dB) | Improvement |
| :--- | :---: | :---: | :---: |
| Otsu | 0.6898 | 12.48 | - |
| Sauvola | 0.7057 | 14.20 | +2.3% |
| Standard U-Net | 0.8394 | 16.49 | +21.8% |
| **APN-Bin (Proposed)** | **0.8744** | **17.29** | **+27.0%** |

**Key Gains:**
- +4.2% over U-Net  
- +23.9% over Sauvola  

---

## 🛠️ Installation & Setup

```bash
# Clone the repository
git clone https://github.com/Deepanshu-Sain/APN-Hybrid-Document-Binarization.git
cd APN-Hybrid-Document-Binarization

# Create a virtual environment (optional)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
