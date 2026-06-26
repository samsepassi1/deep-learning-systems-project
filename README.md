# Deep Learning Systems — CNN Clothing Classifier

**Student:** Sam Sepassi  
**GitHub Repository:** https://github.com/samsepassi1/deep-learning-systems-project  
**Dataset:** Fashion-MNIST (Zalando Research) — 70,000 grayscale images, 10 clothing classes, 28×28 px  
**Task:** 10-class image classification using Convolutional Neural Networks (CNN) in PyTorch

---

## Experiment Summary

| Model | Val Accuracy | Train Accuracy | Val Loss |
|---|---|---|---|
| Baseline CNN (2-block, no dropout) | 86.8% | 91.8% | 0.523 |
| Experimental CNN (3-block + Dropout 0.4) | **88.8%** | 89.2% | **0.376** |

**Key finding:** The Shirt class had the lowest per-class accuracy (62.7% baseline) due to visual similarity with T-shirt, Pullover, and Coat at 28×28 resolution. Adding depth + Dropout improved Shirt accuracy to 67.3% (+4.6%).

---

## Repository Structure

```
deep-learning-systems-project/
├── deep_learning.ipynb                        # Main notebook (runs top-to-bottom)
├── Deep_Learning_Systems_Analysis_Report.pdf  # Full experiment report with citations
├── requirements.txt                           # Python environment
├── fig1_training_curves.png                   # Train/val loss & accuracy curves
├── fig2_confusion_matrix_baseline.png         # Confusion matrix — Baseline CNN
├── fig3_per_class_accuracy.png                # Per-class accuracy comparison
├── DATASET_ACCESS.txt                         # Dataset sourcing instructions
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Open the notebook
```bash
jupyter notebook deep_learning.ipynb
```

Run all cells top-to-bottom (**Kernel → Restart & Run All**).  
Fashion-MNIST downloads automatically via `torchvision` on first run — no manual dataset download needed.

---

## Dataset

Fashion-MNIST is a publicly available benchmark from Zalando Research:  
https://github.com/zalandoresearch/fashion-mnist  

70,000 grayscale 28×28 images across 10 classes. Downloads automatically via:
```python
torchvision.datasets.FashionMNIST(root='data', download=True, ...)
```

---

## Citations

- LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature, 521*, 436–444.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
- Srivastava, N. et al. (2014). Dropout. *JMLR, 15*(1), 1929–1958.
- Kingma, D. P., & Ba, J. (2015). Adam. *ICLR 2015*.
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST. *arXiv:1708.07747*.
- Barocas, S., & Hardt, M. (2017). *Fairness in Machine Learning*. NeurIPS Tutorial.
- Mitchell, M. et al. (2019). Model cards for model reporting. *ACM FAccT*.
