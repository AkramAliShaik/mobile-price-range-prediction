"""
Mobile Phone Price Range Prediction - Model Training Script

This script performs:
1. Data Understanding
2. Data Cleaning (missing values, duplicates, invalid values, IQR outliers)
3. Feature Engineering (creating meaningful derived features)
4. Data Preprocessing (train/validation split, imputation, scaling without data leakage)
5. Model Building (Logistic Regression vs Decision Tree Classifier)
6. Model Evaluation (metrics, classification report, confusion matrix)
7. Model Saving (saving model and preprocessing objects to artifacts/model.pkl)
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
CM_IMAGE_PATH = ARTIFACTS_DIR / "confusion_matrix.png"

RANDOM_STATE = 42
TARGET_COLUMN = "price_range"

ORIGINAL_FEATURES = [
    "battery_power",
    "blue",
    "clock_speed",
    "dual_sim",
    "fc",
    "four_g",
    "int_memory",
    "m_dep",
    "mobile_wt",
    "n_cores",
    "pc",
    "px_height",
    "px_width",
    "ram",
    "sc_h",
    "sc_w",
    "talk_time",
    "three_g",
    "touch_screen",
    "wifi",
]

BINARY_FEATURES = ["blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"]
CONTINUOUS_FEATURES = [col for col in ORIGINAL_FEATURES if col not in BINARY_FEATURES]

PRICE_RANGE_LABELS = {
    0: "Low Cost",
    1: "Medium Cost",
    2: "High Cost",
    3: "Very High Cost",
}


# ==============================================================================
# FEATURE ENGINEERING HELPER (shared with app.py for consistency)
# ==============================================================================
def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from original mobile phone specifications."""
    data = df.copy()

    # 1. total_camera_mp: Sum of front (fc) and primary (pc) camera megapixels.
    # Represents overall camera capability; higher-end phones usually have better cameras.
    data["total_camera_mp"] = data["fc"] + data["pc"]

    # 2. total_pixel_count: Product of screen pixel height and pixel width.
    # Represents total display resolution (sharpness), which is more informative than one dimension alone.
    data["total_pixel_count"] = data["px_height"] * data["px_width"]

    # 3. memory_capacity: Combined RAM (MB) and internal storage converted to MB (int_memory * 1024).
    # Represents overall memory and storage capacity, a key driver of smartphone pricing tiers.
    data["memory_capacity"] = data["ram"] + (data["int_memory"] * 1024)

    return data


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # 1. DATA UNDERSTANDING
    # ==========================================================================
    print("\n--- 1. DATA UNDERSTANDING ---")
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print("\nData types:")
    print(df.dtypes)
    print("\nBasic statistical summary (first 5 columns shown):")
    print(df.describe().round(2).iloc[:, :5])
    print(f"\nTarget column: {TARGET_COLUMN}")
    class_counts = df[TARGET_COLUMN].value_counts().sort_index()
    print("Target class distribution:")
    for cls_id, count in class_counts.items():
        print(f"  Class {cls_id} ({PRICE_RANGE_LABELS[cls_id]}): {count} records")

    # ==========================================================================
    # 2. DATA CLEANING
    # ==========================================================================
    print("\n--- 2. DATA CLEANING ---")
    rows_before = len(df)

    # Check missing values
    missing_count = int(df.isna().sum().sum())
    if missing_count == 0:
        print("Missing values: 0 found.")
    else:
        print(f"Missing values found: {missing_count} (will be imputed on training split).")

    # Check and remove duplicate records
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count == 0:
        print("Duplicate records: 0 found.")
    else:
        df = df.drop_duplicates().copy()
        print(f"Duplicate records removed: {duplicate_count}")

    # Check invalid or inconsistent values (negative numbers or non-binary flags)
    negative_count = int((df[ORIGINAL_FEATURES] < 0).sum().sum())
    invalid_binary_count = 0
    for col in BINARY_FEATURES:
        invalid_mask = ~df[col].isin([0, 1])
        invalid_binary_count += int(invalid_mask.sum())
    print(f"Negative values in features: {negative_count}")
    print(f"Invalid binary values (outside 0/1): {invalid_binary_count}")

    # Identify outliers using the Interquartile Range (IQR) method on continuous features
    iqr_outliers = {}
    for col in CONTINUOUS_FEATURES:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        count = int(((df[col] < lower_bound) | (df[col] > upper_bound)).sum())
        if count > 0:
            iqr_outliers[col] = count

    print(f"IQR-flagged outliers in continuous features: {iqr_outliers}")
    outlier_decision = (
        "All IQR-flagged outliers were retained because values such as 19 MP front camera "
        "or 1960 px screen height represent realistic smartphone specifications, not data errors."
    )
    print(f"Outlier decision: {outlier_decision}")

    # ==========================================================================
    # 3. FEATURE ENGINEERING
    # ==========================================================================
    print("\n--- 3. FEATURE ENGINEERING ---")
    df_engineered = add_engineered_features(df)
    engineered_cols = ["total_camera_mp", "total_pixel_count", "memory_capacity"]
    all_features = ORIGINAL_FEATURES + engineered_cols
    print(f"Added {len(engineered_cols)} engineered features: {engineered_cols}")
    print(f"Total input features now: {len(all_features)}")

    # ==========================================================================
    # 4. DATA PREPROCESSING
    # ==========================================================================
    print("\n--- 4. DATA PREPROCESSING ---")
    X = df_engineered[all_features]
    y = df_engineered[TARGET_COLUMN].astype(int)

    # Check for categorical columns requiring encoding
    categorical_cols = list(X.select_dtypes(include=["object", "category"]).columns)
    if not categorical_cols:
        print("Categorical encoding: All 23 features are already numeric; no encoding needed.")
    else:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    # Split into 80% training and 20% validation sets (stratified to preserve class balance)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train/Validation split: {len(X_train)} training rows, {len(X_valid)} validation rows")

    # Fit imputer ONLY on training data to avoid data leakage
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    X_valid_imputed = imputer.transform(X_valid)

    # Fit StandardScaler ONLY on training data to avoid data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_valid_scaled = scaler.transform(X_valid_imputed)
    print("Applied median imputation and StandardScaler (fitted strictly on training split).")

    # ==========================================================================
    # 5. MODEL BUILDING (Compare ONLY Two Algorithms)
    # ==========================================================================
    print("\n--- 5. MODEL BUILDING ---")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_valid_scaled)
        trained_models[name] = (model, y_pred)

        results.append(
            {
                "model": name,
                "accuracy": float(accuracy_score(y_valid, y_pred)),
                "precision": float(precision_score(y_valid, y_pred, average="macro", zero_division=0)),
                "recall": float(recall_score(y_valid, y_pred, average="macro", zero_division=0)),
                "f1_score": float(f1_score(y_valid, y_pred, average="macro", zero_division=0)),
            }
        )

    # ==========================================================================
    # 6. MODEL EVALUATION
    # ==========================================================================
    print("\n--- 6. MODEL EVALUATION ---")
    comparison_df = pd.DataFrame(results).sort_values(by="f1_score", ascending=False).reset_index(drop=True)
    print("Validation Comparison:")
    print(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["model"])
    best_model, best_pred = trained_models[best_model_name]

    selection_reason = (
        f"{best_model_name} was selected because it achieved the highest validation macro F1-score "
        f"({best_row['f1_score']:.4f}) and validation accuracy ({best_row['accuracy']:.4f})."
    )
    print(f"\nSelected Model: {selection_reason}")

    print(f"\nClassification Report ({best_model_name}):")
    target_names = [f"{k} ({v})" for k, v in PRICE_RANGE_LABELS.items()]
    print(classification_report(y_valid, best_pred, target_names=target_names, zero_division=0))

    # Generate and save confusion matrix for the selected model
    cm = confusion_matrix(y_valid, best_pred, labels=[0, 1, 2, 3])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[PRICE_RANGE_LABELS[i] for i in range(4)],
        yticklabels=[PRICE_RANGE_LABELS[i] for i in range(4)],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_model_name}", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Category", fontsize=11)
    ax.set_ylabel("Actual Category", fontsize=11)
    plt.tight_layout()
    fig.savefig(CM_IMAGE_PATH, dpi=150)
    plt.close(fig)

    # Save dynamic metrics to artifacts/metrics.json
    metrics_payload = {
        "dataset": {
            "total_records": int(len(df)),
            "original_features": len(ORIGINAL_FEATURES),
            "engineered_features": len(engineered_cols),
            "target_column": TARGET_COLUMN,
            "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        },
        "data_cleaning": {
            "rows_before_cleaning": rows_before,
            "missing_values": missing_count,
            "duplicates_removed": duplicate_count,
            "negative_values": negative_count,
            "invalid_binary_values": invalid_binary_count,
            "iqr_outliers": iqr_outliers,
            "outlier_decision": outlier_decision,
        },
        "selected_model": best_model_name,
        "selection_reason": selection_reason,
        "accuracy": float(best_row["accuracy"]),
        "precision": float(best_row["precision"]),
        "recall": float(best_row["recall"]),
        "f1_score": float(best_row["f1_score"]),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_valid, best_pred, target_names=target_names, output_dict=True, zero_division=0
        ),
        "model_comparison": results,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # ==========================================================================
    # 7. MODEL SAVING
    # ==========================================================================
    print("\n--- 7. MODEL SAVING ---")
    artifact = {
        "model": best_model,
        "imputer": imputer,
        "scaler": scaler,
        "feature_columns": all_features,
        "model_name": best_model_name,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved model & preprocessing pipeline to: {MODEL_PATH}")
    print(f"Saved evaluation metrics to: {METRICS_PATH}")
    print(f"Saved confusion matrix plot to: {CM_IMAGE_PATH}")


if __name__ == "__main__":
    main()
