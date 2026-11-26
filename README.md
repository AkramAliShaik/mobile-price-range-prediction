# Mobile Phone Price Range Prediction Using Machine Learning

A clean, beginner-friendly **multi-class classification** project that predicts a mobile phone's relative price category (`0 = Low Cost`, `1 = Medium Cost`, `2 = High Cost`, `3 = Very High Cost`) from its hardware specifications.

> **Note:** This model predicts relative price categories from the dataset, **not** an exact price in rupees.

---

## Project Structure

```text
mobile_price_prediction/
│
├── app.py                  # Streamlit web application
├── train_model.py          # Data understanding, cleaning, feature engineering, training & evaluation
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
│
├── data/
│   ├── train.csv           # 2,000 labelled records (20 features + price_range)
│   └── test.csv            # 1,000 unlabelled records (id + 20 features, no target)
│
└── artifacts/
    ├── model.pkl           # Saved best model + fitted imputer & scaler
    ├── metrics.json        # Dynamic validation metrics & cleaning summary
    └── confusion_matrix.png
```

---

## Problem Statement & Objective

- **Problem Statement:** Given 20 hardware specifications of a mobile phone (RAM, battery power, camera megapixels, screen resolution, connectivity, etc.), classify the device into one of four price tiers (`0`, `1`, `2`, or `3`).
- **Objective:** Build an end-to-end supervised machine learning pipeline and deploy it as an interactive Streamlit web app.

---

## Dataset Details

Source: Kaggle Mobile Price Classification Dataset

- **Training dataset (`data/train.csv`):** 2,000 records, 20 input features, target column `price_range` (500 records per class).
- **Test dataset (`data/test.csv`):** 1,000 records, `id` + 20 input features (no `price_range` target; not used for accuracy/evaluation).

---

## ML Pipeline Overview

1. **Data Cleaning (`train_model.py`):**
   - Checked missing values (`0` found), duplicate records (`0` found), negative values (`0` found), and binary column validity (`0` invalid).
   - Identified outliers using the **IQR method** (`fc`: 18 rows, `px_height`: 2 rows) and **retained** them because they represent valid smartphone specifications (e.g., 19 MP front camera, 1960 px height).
2. **Feature Engineering (`add_engineered_features` in `train_model.py`):**
   - `total_camera_mp = fc + pc` — Combined front and primary camera megapixels.
   - `total_pixel_count = px_height * px_width` — Total display resolution in pixels.
   - `memory_capacity = ram + (int_memory * 1024)` — Combined RAM and internal storage in MB.
3. **Preprocessing (`train_model.py`):**
   - Verified all 23 features are numeric (no categorical encoding needed).
   - Stratified 80/20 train-validation split (`1,600` train / `400` validation, `random_state=42`).
   - Fitted `SimpleImputer(strategy="median")` and `StandardScaler()` **only on the training split** to prevent data leakage.
4. **Algorithms Compared (`train_model.py`):**
   - **Logistic Regression** vs. **Decision Tree Classifier**
   - **Selected Model:** **Logistic Regression** (96.00% accuracy, 0.9599 macro F1-score vs. Decision Tree's 84.75% accuracy, 0.8476 macro F1-score).
5. **Model Saving (`artifacts/model.pkl`):**
   - Saved the selected model, fitted `imputer`, fitted `scaler`, and feature list using `joblib`.

---

## Installation & Execution

### 1. Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Train and evaluate the model

```powershell
python train_model.py
```

### 3. Run the Streamlit app

```powershell
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Deployment on GitHub & Streamlit Community Cloud

1. Push the project files (`app.py`, `train_model.py`, `requirements.txt`, `README.md`, `data/`, `artifacts/`) to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy**. Because `artifacts/model.pkl` and `artifacts/metrics.json` are included, the app loads immediately without retraining.

---

## Faculty Presentation Mapping (10 Requirements)

| # | Presentation Requirement | Where It Is Implemented |
|---|---|---|
| 1 | Project Introduction & Overview | `app.py` (Section A) & `README.md` |
| 2 | Problem Statement & Objective | `app.py` (Section A) & `README.md` |
| 3 | Dataset Understanding | `train_model.py` (Section 1) & `app.py` (Section B) |
| 4 | Data Cleaning & IQR Outlier Handling | `train_model.py` (Section 2) |
| 5 | Feature Engineering | `train_model.py` (`add_engineered_features`, Section 3) |
| 6 | Data Preprocessing & Leakage Prevention | `train_model.py` (Section 4: 80/20 stratified split, train-only fit) |
| 7 | Model Building & Comparison (2 Algorithms) | `train_model.py` (Section 5: Logistic Regression & Decision Tree) |
| 8 | Model Evaluation & Confusion Matrix | `train_model.py` (Section 6), `artifacts/metrics.json`, `app.py` (Section C) |
| 9 | Model Saving & Reuse | `train_model.py` (Section 7 -> `artifacts/model.pkl`), `app.py` |
| 10 | Interactive Streamlit Web App | `app.py` (Sections A–D) |
