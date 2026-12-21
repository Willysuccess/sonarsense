from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "sonar_svc_pipeline.joblib"
METRICS_PATH = ROOT / "model" / "validation_metrics.json"
ROBUSTNESS_PATH = ROOT / "model" / "synthetic_validation_summary.json"
FEATURE_COUNT = 60

st.set_page_config(
    page_title="SonarSense | Rock or Mine",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.03em; }
    .stApp { background: #f7f9fc; }
    [data-testid="stSidebar"] { background: #10233f; }
    [data-testid="stSidebar"] * { color: #e8f0fb !important; }
    [data-testid="stSidebar"] .stCaption { color: #aabbd2 !important; }
    .hero { background: linear-gradient(135deg, #10233f 0%, #1d4770 100%); color: white; border-radius: 22px; padding: 34px 38px; margin: 8px 0 24px; box-shadow: 0 12px 30px rgba(16,35,63,.16); }
    .hero-kicker { color: #8bd8d0; text-transform: uppercase; letter-spacing: .14em; font-size: 12px; font-weight: 700; margin-bottom: 10px; }
    .hero h1 { color: white; font-size: 42px; line-height: 1.05; margin: 0 0 12px; }
    .hero p { color: #d7e6f5; font-size: 16px; max-width: 700px; margin: 0; line-height: 1.6; }
    .section-card { background: white; border: 1px solid #e4eaf2; border-radius: 18px; padding: 24px; box-shadow: 0 6px 18px rgba(28,49,79,.05); margin-bottom: 18px; }
    .section-title { color: #10233f; font-family: 'Space Grotesk', sans-serif; font-size: 20px; font-weight: 700; margin-bottom: 4px; }
    .section-subtitle { color: #68788e; font-size: 14px; margin-bottom: 18px; }
    .result-card { border-radius: 20px; padding: 26px; color: white; margin: 14px 0 20px; }
    .result-card.rock { background: linear-gradient(135deg, #176b66, #2a9d8f); }
    .result-card.mine { background: linear-gradient(135deg, #8b3d4a, #c85c5c); }
    .result-label { text-transform: uppercase; letter-spacing: .14em; font-size: 12px; font-weight: 700; opacity: .82; }
    .result-name { font-family: 'Space Grotesk', sans-serif; font-size: 38px; font-weight: 700; margin: 6px 0; }
    .result-copy { font-size: 14px; opacity: .9; }
    .status-pill { display: inline-block; background: #dff6ee; color: #17735d; border-radius: 99px; padding: 6px 11px; font-size: 12px; font-weight: 700; }
    .metric-box { background: #f3f7fb; border-radius: 14px; padding: 15px; text-align: center; border: 1px solid #e4eaf2; }
    .metric-value { color: #10233f; font-family: 'Space Grotesk', sans-serif; font-size: 24px; font-weight: 700; }
    .metric-caption { color: #708096; font-size: 12px; margin-top: 2px; }
    div[data-testid="stForm"] { border: 0; padding: 0; }
    .stButton > button { border-radius: 10px; font-weight: 700; min-height: 44px; }
    .stDownloadButton > button { border-radius: 10px; font-weight: 600; }
    [data-testid="stFileUploader"] { background: #f8fbfe; border: 1px dashed #aebfd3; border-radius: 14px; padding: 8px; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}


@st.cache_data
def load_robustness():
    if ROBUSTNESS_PATH.exists():
        return pd.DataFrame(json.loads(ROBUSTNESS_PATH.read_text()))
    return pd.DataFrame()


def predict_frame(model, frame):
    values = frame.apply(pd.to_numeric, errors="coerce")
    if values.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Each scan must contain exactly {FEATURE_COUNT} numeric measurements.")
    if values.isna().any().any():
        raise ValueError("The scan contains blank or non-numeric values.")
    probabilities = model.predict_proba(values)
    predictions = model.predict(values)
    return predictions, probabilities


def label_for(value):
    return "Mine" if int(value) == 1 else "Rock"


def render_result(prediction, probabilities):
    label = label_for(prediction)
    mine_probability = float(probabilities[1])
    confidence = max(mine_probability, 1 - mine_probability)
    style = "mine" if label == "Mine" else "rock"
    explanation = (
        "The signal pattern is closer to the mine examples learned by the model."
        if label == "Mine"
        else "The signal pattern is closer to the rock examples learned by the model."
    )
    st.markdown(
        f"<div class='result-card {style}'><div class='result-label'>Analysis complete</div>"
        f"<div class='result-name'>{label}</div><div class='result-copy'>{explanation}</div></div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    with left:
        st.markdown(
            f"<div class='metric-box'><div class='metric-value'>{confidence:.1%}</div>"
            "<div class='metric-caption'>Model confidence</div></div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"<div class='metric-box'><div class='metric-value'>{mine_probability:.1%}</div>"
            "<div class='metric-caption'>Estimated mine probability</div></div>",
            unsafe_allow_html=True,
        )
    st.progress(mine_probability, text="Mine probability")
    st.caption("Confidence is a model estimate, not a guaranteed physical probability or a safety certification.")


def normalize_upload(uploaded_file):
    raw = pd.read_csv(uploaded_file, header=None)
    # Support the provided 60-column no-header format and the template's named-header format.
    first_row = raw.iloc[0].astype(str).str.lower().tolist()
    if any(value.startswith("feature_") for value in first_row):
        raw = raw.iloc[1:].reset_index(drop=True)
    if raw.shape[1] == 61:
        last_values = raw.iloc[:, -1].astype(str).str.strip().str.upper()
        if last_values.isin(["R", "M"]).all():
            raw = raw.iloc[:, :60]
    return raw


model = load_model()
metrics = load_metrics()
robustness = load_robustness()

with st.sidebar:
    st.markdown("## SonarSense")
    st.caption("Rock versus mine signal analysis")
    st.divider()
    st.markdown("### How it works")
    st.write("Provide the 60 energy measurements from one sonar return. The trained pipeline scales the signal and classifies its pattern.")
    st.markdown("### Current model")
    st.markdown("**RBF Support Vector Classifier**")
    st.caption("Trained on the supplied UCI sonar benchmark dataset.")
    st.divider()
    if metrics:
        st.markdown("### Validation snapshot")
        st.metric("Cross-validation accuracy", f"{metrics['accuracy']['mean']:.1%}")
        st.metric("ROC-AUC", f"{metrics['roc_auc']['mean']:.1%}")
    with st.expander("Synthetic robustness checks"):
        st.caption("Controlled perturbations of the training rows. These are not independent external validation.")
        if not robustness.empty:
            view = robustness[["condition", "accuracy_mean", "roc_auc_mean"]].copy()
            view["condition"] = view["condition"].str.replace("_", " ").str.title()
            view["accuracy_mean"] = view["accuracy_mean"].map(lambda value: f"{value:.1%}")
            view["roc_auc_mean"] = view["roc_auc_mean"].map(lambda value: f"{value:.1%}")
            view.columns = ["Condition", "Accuracy", "ROC-AUC"]
            st.dataframe(view, hide_index=True, use_container_width=True)
        else:
            st.info("Synthetic robustness results are not available.")
    st.caption("Prototype only. Validate with new labeled sonar measurements before operational use.")

st.markdown(
    """
    <div class='hero'>
      <div class='hero-kicker'>Sonar intelligence workspace</div>
      <h1>Rock or mine?</h1>
      <p>Turn a sonar return into a clear, easy-to-read classification. Analyze one scan carefully or process a batch of scans in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<span class='status-pill'>Model ready</span>", unsafe_allow_html=True)
st.write("")

single_tab, batch_tab = st.tabs(["Single scan", "Batch analysis"])

with single_tab:
    st.markdown(
        "<div class='section-card'><div class='section-title'>Enter scan measurements</div>"
        "<div class='section-subtitle'>Add the 60 sonar energy values in their original order. Values are commonly between 0 and 1.</div></div>",
        unsafe_allow_html=True,
    )
    with st.form("single_scan_form"):
        values = []
        for group_start in range(0, FEATURE_COUNT, 20):
            st.markdown(f"**Signal measurements {group_start + 1}–{group_start + 20}**")
            group_cols = st.columns(5)
            for i in range(20):
                idx = group_start + i
                with group_cols[i % 5]:
                    values.append(st.number_input(f"Feature {idx + 1}", min_value=0.0, max_value=1.0, value=0.0, step=0.0001, format="%.4f", key=f"single_{idx}"))
        st.write("")
        submitted = st.form_submit_button("Analyze sonar scan", type="primary", use_container_width=True)

    if submitted:
        try:
            predictions, probabilities = predict_frame(model, pd.DataFrame([values]))
            render_result(predictions[0], probabilities[0])
        except Exception as exc:
            st.error(str(exc))

with batch_tab:
    st.markdown(
        "<div class='section-card'><div class='section-title'>Analyze multiple scans</div>"
        "<div class='section-subtitle'>Upload a CSV with 60 numeric feature columns. The app will return a prediction and mine probability for every row.</div></div>",
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader("Choose a sonar CSV", type=["csv"], help="Use one scan per row and 60 feature columns. The app also accepts the provided template with a final label column.")
    if uploaded is not None:
        try:
            frame = normalize_upload(uploaded)
            predictions, probabilities = predict_frame(model, frame)
            output = frame.copy()
            output["prediction"] = [label_for(value) for value in predictions]
            output["mine_probability"] = probabilities[:, 1].round(4)
            mine_count = int((predictions == 1).sum())
            rock_count = int((predictions == 0).sum())
            st.success(f"Analysis complete: {len(output)} scan(s) classified.")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Total scans", len(output))
            with c2:
                st.metric("Predicted mines", mine_count)
            with c3:
                st.metric("Predicted rocks", rock_count)
            st.dataframe(output, use_container_width=True, hide_index=True)
            st.download_button("Download analysis results", output.to_csv(index=False), "sonar_analysis_results.csv", "text/csv", use_container_width=True)
        except Exception as exc:
            st.error(str(exc))
    else:
        st.info("Upload a CSV to see the analysis results here.")
