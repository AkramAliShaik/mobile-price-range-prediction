"""
Mobile Price Range Prediction - Streamlit Web Application
Clean academic UI with solid colours, high-contrast typography, and no decorative elements.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train_model import ORIGINAL_FEATURES, PRICE_RANGE_LABELS, add_engineered_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
CM_IMAGE_PATH = BASE_DIR / "artifacts" / "confusion_matrix.png"

st.set_page_config(
    page_title="Mobile Price Range Prediction",
    layout="wide",
)

# Restrained academic palette using solid colours and accessible contrast
st.markdown(
    """
    <style>
        .stApp {
            background-color: #FFFFFF;
            color: #202B38;
        }
        /* Ensure all headings and labels remain dark and readable */
        h1, h2, h3, h4, h5, h6 {
            color: #163A63 !important;
        }
        p, li, label, .stMarkdown {
            color: #202B38;
        }
        .header-container {
            background-color: #F5F7FA;
            border: 1px solid #D9E0E8;
            border-left: 5px solid #163A63;
            border-radius: 8px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.5rem;
        }
        .header-title {
            color: #163A63 !important;
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }
        .header-subtitle {
            color: #2563A6 !important;
            font-size: 1.05rem;
            font-weight: 600;
            margin: 0 0 0.6rem 0;
        }
        .header-desc {
            color: #202B38 !important;
            font-size: 0.98rem;
            margin: 0;
        }
        .section-heading {
            color: #163A63 !important;
            font-size: 1.35rem;
            font-weight: 700;
            border-bottom: 2px solid #D9E0E8;
            padding-bottom: 0.4rem;
            margin-top: 1.75rem;
            margin-bottom: 1rem;
        }
        .group-heading {
            color: #163A63 !important;
            font-size: 1.05rem;
            font-weight: 600;
            margin-top: 1rem;
            margin-bottom: 0.5rem;
            padding-bottom: 0.25rem;
            border-bottom: 1px solid #D9E0E8;
        }
        .metric-card {
            background-color: #F5F7FA;
            border: 1px solid #D9E0E8;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .metric-label {
            color: #536273;
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.3rem;
        }
        .metric-value {
            color: #163A63;
            font-size: 1.5rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .metric-note {
            color: #536273;
            font-size: 0.82rem;
            margin-top: 0.25rem;
        }
        .overview-box {
            background-color: #F5F7FA;
            border: 1px solid #D9E0E8;
            border-radius: 8px;
            padding: 1.15rem 1.35rem;
            height: 100%;
        }
        .overview-box h4 {
            color: #163A63 !important;
            margin: 0 0 0.4rem 0;
            font-size: 1.02rem;
        }
        .overview-box p {
            color: #202B38;
            margin: 0;
            font-size: 0.95rem;
        }
        .result-card {
            background-color: #EDF4FC;
            border: 1px solid #2563A6;
            border-left: 5px solid #163A63;
            border-radius: 8px;
            padding: 1.25rem 1.5rem;
            margin-top: 1.25rem;
        }
        .result-title {
            color: #163A63 !important;
            font-size: 1.25rem;
            font-weight: 700;
            margin: 0 0 0.4rem 0;
        }
        .result-text {
            color: #202B38;
            font-size: 0.95rem;
            margin: 0;
        }
        /* Solid navy submit button with white text */
        div[data-testid="stFormSubmitButton"] > button {
            background-color: #163A63 !important;
            color: #FFFFFF !important;
            border: 1px solid #163A63 !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
            padding: 0.6rem 1.25rem !important;
        }
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #2563A6 !important;
            border-color: #2563A6 !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stFormSubmitButton"] > button p {
            color: #FFFFFF !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_saved_artifact():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_saved_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def metric_card(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="metric-note">{note}</div>' if note else ""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f"{note_html}"
        f"</div>"
    )


def yes_no_input(label: str, default_yes: bool = True, key: str = "") -> int:
    choice = st.selectbox(
        label,
        options=["Yes", "No"],
        index=0 if default_yes else 1,
        key=key,
    )
    return 1 if choice == "Yes" else 0


if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("Model artifacts not found. Please run `python train_model.py` first.")
    st.stop()

artifact = load_saved_artifact()
metrics = load_saved_metrics()
dataset_info = metrics["dataset"]

# ==============================================================================
# HEADER
# ==============================================================================
st.markdown(
    """
    <div class="header-container">
        <div class="header-title">Mobile Price Range Prediction</div>
        <div class="header-subtitle">A Machine Learning Classification Project</div>
        <p class="header-desc">
            This application uses a trained supervised classification model to estimate a smartphone's
            relative price category (Low Cost, Medium Cost, High Cost, or Very High Cost) from its hardware specifications.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PROJECT OVERVIEW
# ==============================================================================
st.markdown('<div class="section-heading">Project Overview</div>', unsafe_allow_html=True)

ov_col1, ov_col2 = st.columns(2)
with ov_col1:
    st.markdown(
        """
        <div class="overview-box">
            <h4>Project Objective</h4>
            <p>
                Predict one of four mobile phone price categories based on 20 original hardware specifications
                and 3 engineered features, supporting quick product-tier estimation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with ov_col2:
    st.markdown(
        """
        <div class="overview-box">
            <h4>Multi-Class Classification</h4>
            <p>
                Rather than predicting an exact currency price, the model assigns each device to a discrete
                category from 0 (Low Cost) to 3 (Very High Cost) using learned patterns from training data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==============================================================================
# DATASET OVERVIEW
# ==============================================================================
st.markdown('<div class="section-heading">Dataset Overview</div>', unsafe_allow_html=True)

ds_cols = st.columns(4)
with ds_cols[0]:
    st.markdown(
        metric_card("Training Records", f"{dataset_info['total_records']:,}", "Labelled mobile devices"),
        unsafe_allow_html=True,
    )
with ds_cols[1]:
    st.markdown(
        metric_card(
            "Input Features",
            f"{dataset_info['original_features']} + {dataset_info['engineered_features']}",
            "20 original + 3 engineered",
        ),
        unsafe_allow_html=True,
    )
with ds_cols[2]:
    st.markdown(
        metric_card("Target Categories", "4", "Balanced across 500 rows each"),
        unsafe_allow_html=True,
    )
with ds_cols[3]:
    st.markdown(
        metric_card("Target Variable", dataset_info["target_column"], "Classes 0, 1, 2, and 3"),
        unsafe_allow_html=True,
    )

# ==============================================================================
# MODEL PERFORMANCE
# ==============================================================================
st.markdown('<div class="section-heading">Model Performance</div>', unsafe_allow_html=True)

perf_cols = st.columns(5)
with perf_cols[0]:
    st.markdown(metric_card("Selected Model", metrics["selected_model"]), unsafe_allow_html=True)
with perf_cols[1]:
    st.markdown(metric_card("Validation Accuracy", f"{metrics['accuracy'] * 100:.2f}%"), unsafe_allow_html=True)
with perf_cols[2]:
    st.markdown(metric_card("Macro Precision", f"{metrics['precision']:.4f}"), unsafe_allow_html=True)
with perf_cols[3]:
    st.markdown(metric_card("Macro Recall", f"{metrics['recall']:.4f}"), unsafe_allow_html=True)
with perf_cols[4]:
    st.markdown(metric_card("Macro F1-Score", f"{metrics['f1_score']:.4f}"), unsafe_allow_html=True)

st.write("")
st.caption(metrics["selection_reason"])

comp_col, cm_col = st.columns([1.15, 1])
with comp_col:
    st.markdown('<div class="group-heading">Algorithm Comparison (80/20 Stratified Split)</div>', unsafe_allow_html=True)
    comp_df = pd.DataFrame(metrics["model_comparison"])
    comp_df.columns = ["Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    st.dataframe(
        comp_df.style.format(
            {"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}
        ),
        hide_index=True,
        use_container_width=True,
    )
with cm_col:
    if CM_IMAGE_PATH.exists():
        st.markdown('<div class="group-heading">Validation Confusion Matrix</div>', unsafe_allow_html=True)
        st.image(str(CM_IMAGE_PATH), use_container_width=True)

# ==============================================================================
# MOBILE PHONE PREDICTION FORM
# ==============================================================================
st.markdown('<div class="section-heading">Mobile Phone Price Prediction</div>', unsafe_allow_html=True)
st.write("Enter the hardware specifications below and click **Predict Price Range** to classify the device.")

with st.form("prediction_form"):
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="group-heading">1. Performance</div>', unsafe_allow_html=True)
        clock_speed = st.slider("Processor Clock Speed (GHz)", 0.5, 3.0, 1.5, step=0.1)
        n_cores = st.slider("Number of CPU Cores", 1, 8, 4, step=1)
        mobile_wt = st.slider("Mobile Weight (grams)", 80, 200, 140, step=1)

        st.markdown('<div class="group-heading">2. Memory and Storage</div>', unsafe_allow_html=True)
        ram = st.slider("RAM (MB)", 256, 3998, 2146, step=32)
        int_memory = st.slider("Internal Storage (GB)", 2, 64, 32, step=2)

        st.markdown('<div class="group-heading">3. Camera</div>', unsafe_allow_html=True)
        fc = st.slider("Front Camera (MP)", 0, 19, 4, step=1)
        pc = st.slider("Primary Camera (MP)", 0, 20, 10, step=1)

    with col_right:
        st.markdown('<div class="group-heading">4. Display</div>', unsafe_allow_html=True)
        px_height = st.number_input("Pixel Resolution Height", min_value=0, max_value=1960, value=645, step=10)
        px_width = st.number_input("Pixel Resolution Width", min_value=500, max_value=1998, value=1252, step=10)
        sc_h = st.slider("Screen Height (cm)", 5, 19, 12, step=1)
        sc_w = st.slider("Screen Width (cm)", 0, 18, 6, step=1)
        m_dep = st.slider("Mobile Thickness / Depth (cm)", 0.1, 1.0, 0.5, step=0.1)

        st.markdown('<div class="group-heading">5. Battery and Connectivity</div>', unsafe_allow_html=True)
        battery_power = st.slider("Battery Capacity (mAh)", 501, 1998, 1239, step=10)
        talk_time = st.slider("Talk Time (hours)", 2, 20, 11, step=1)

        conn_c1, conn_c2, conn_c3 = st.columns(3)
        with conn_c1:
            blue = yes_no_input("Bluetooth", default_yes=True, key="blue")
            dual_sim = yes_no_input("Dual SIM", default_yes=True, key="dual_sim")
        with conn_c2:
            four_g = yes_no_input("4G Support", default_yes=True, key="four_g")
            three_g = yes_no_input("3G Support", default_yes=True, key="three_g")
        with conn_c3:
            touch_screen = yes_no_input("Touchscreen", default_yes=True, key="touch_screen")
            wifi = yes_no_input("Wi-Fi", default_yes=True, key="wifi")

    st.write("")
    submitted = st.form_submit_button("Predict Price Range", use_container_width=True)

if submitted:
    user_input = {
        "battery_power": battery_power,
        "blue": blue,
        "clock_speed": clock_speed,
        "dual_sim": dual_sim,
        "fc": fc,
        "four_g": four_g,
        "int_memory": int_memory,
        "m_dep": m_dep,
        "mobile_wt": mobile_wt,
        "n_cores": n_cores,
        "pc": pc,
        "px_height": px_height,
        "px_width": px_width,
        "ram": ram,
        "sc_h": sc_h,
        "sc_w": sc_w,
        "talk_time": talk_time,
        "three_g": three_g,
        "touch_screen": touch_screen,
        "wifi": wifi,
    }
    input_df = pd.DataFrame([user_input])[ORIGINAL_FEATURES]
    engineered_df = add_engineered_features(input_df)[artifact["feature_columns"]]
    imputed_data = artifact["imputer"].transform(engineered_df)
    scaled_data = artifact["scaler"].transform(imputed_data)

    predicted_class = int(artifact["model"].predict(scaled_data)[0])
    predicted_label = PRICE_RANGE_LABELS[predicted_class]

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-title">Predicted Category: {predicted_label} (Category {predicted_class})</div>
            <p class="result-text">
                This is a machine learning classification estimate based on the entered hardware specifications
                and derived features. It indicates a relative price tier rather than an exact currency price.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.caption("Academic Machine Learning Project | Multi-Class Classification | Python, Scikit-learn, and Streamlit")
