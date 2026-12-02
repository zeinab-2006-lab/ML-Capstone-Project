# ML Capstone Project - Breast Cancer Wisconsin (Diagnostic)

A complete machine-learning pipeline on **one dataset** with **three model types**:
**Regression** (Linear Regression), **Classification** (Logistic Regression) and **Clustering** (K-Means).
It covers data acquisition, cleaning, EDA, scaling, modelling, evaluation and a written report.

> Learning project only - **not** a medical tool.

## Links
- Final report: [`project_report.pdf`](project_report.pdf)
- Google Colab notebook: https://colab.research.google.com/drive/1wJPcpCj4-csr-uBnk3L5Nq8BjOW72-Vq?usp=sharing
- Notebook (in this repo): [`notebooks/ML_Capstone_Project.ipynb`](notebooks/ML_Capstone_Project.ipynb)

## Dataset
- **Breast Cancer Wisconsin (Diagnostic)** - UCI Machine Learning Repository (also available on Kaggle).
- 569 patients, 30 numeric features describing cell nuclei + a label (`M` malignant / `B` benign).
- Class balance: 357 benign, 212 malignant. Missing values: 0.
- `data/breast_cancer_wisconsin.csv` is the raw data (a copy of the UCI dataset as distributed with scikit-learn).
- `data/cleaned_data.csv` is the cleaned data used for modelling (label encoded 0/1 + the 10 "mean" features).

## What we did
| Task | Model | Target | Result (test set) |
|------|-------|--------|-------------------|
| Regression | Linear Regression | `mean_area` | R2 = 0.879, RMSE = 118.1, MSE = 13,946 |
| Classification | Logistic Regression | malignant (1) / benign (0) | Accuracy = 0.930, Precision = 0.886, Recall = 0.929 |
| Clustering | K-Means (K = 2) | none (label not used) | Silhouette = 0.395 |

Key choices (all explained in the notebook):
- Only the 10 "mean" features are used, to keep the project simple.
- Outliers were kept: they are real, mostly malignant, tumours.
- 80/20 split; the scaler is fitted on the training set only (no data leakage).
- For regression, `mean_radius` and `mean_perimeter` are excluded from the inputs because they are almost identical to `mean_area`.
- In classification, missed cancers (false negatives) are the costly error, so recall is discussed together with precision and the decision threshold.

## Project structure
```
ML-Capstone-Project/
├── data/
│   ├── breast_cancer_wisconsin.csv   # raw data
│   └── cleaned_data.csv              # cleaned data
├── notebooks/
│   └── ML_Capstone_Project.ipynb     # all the code, with explanations
├── results/                          # figures (PNG) and metrics.json
├── README.md
├── requirements.txt
└── project_report.pdf
```

## How to run
```bash
# 1. clone the repo
git clone https://github.com/<your-username>/ML-Capstone-Project.git
cd ML-Capstone-Project

# 2. create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. install the libraries
pip install -r requirements.txt     # pandas numpy scikit-learn matplotlib seaborn jupyter

# 4. open the notebook and choose Run All
cd notebooks
jupyter notebook ML_Capstone_Project.ipynb
```
The notebook reads `../data/breast_cancer_wisconsin.csv` and writes all figures to `../results/`.
Every random step uses `random_state=42`, so the numbers are reproducible.
On Google Colab, just upload the notebook and run it: if the data folder is missing it loads the same dataset from scikit-learn.
