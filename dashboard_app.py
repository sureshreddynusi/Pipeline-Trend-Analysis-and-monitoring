import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Pipeline Monitoring & Failure Prediction", layout="wide")

st.title("📊 Pipeline Monitoring & Failure Prediction Dashboard")

# -------------------------------------------
# Load data
# -------------------------------------------
@st.cache_data
def load_data(path):
    return pd.read_csv(path, parse_dates=["timestamp"])

df = load_data("data/gcp_pipeline_full_feature_dataset.csv")

# Sidebar Controls
st.sidebar.header("Controls")
pipeline = st.sidebar.selectbox("Select pipeline", sorted(df["pipeline_id"].unique()))
days = st.sidebar.slider("Days to show", 7, 90, 30)

dfp = df[df["pipeline_id"] == pipeline].sort_values("timestamp").tail(days)

# -------------------------------------------
# METRICS (latest values)
# -------------------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Latest Volume (MB)", int(dfp["data_volume_mb"].iloc[-1]))
col2.metric("Processing Time (s)", int(dfp["processing_time_sec"].iloc[-1]))
col3.metric("Errors", int(dfp["error_count"].iloc[-1]))

# -------------------------------------------
# TIME SERIES CHART
# -------------------------------------------
st.subheader(f"📈 Time series (last {days} days)")
st.line_chart(
    dfp.set_index("timestamp")[[
        "data_volume_mb", "processing_time_sec", "error_count"
    ]]
)

# Resource usage chart
st.subheader("🖥️ Resource Usage")
st.bar_chart(
    dfp.set_index("timestamp")[[
        "cpu_usage_percent", "memory_usage_percent"
    ]]
)

# -------------------------------------------
# Failure Prediction
# -------------------------------------------
st.subheader("🔮 Failure Prediction (latest run)")

model = joblib.load("models/failure_model.pkl")

features = [
    "data_volume_mb","processing_time_sec","error_count","retry_count",
    "cpu_usage_percent","memory_usage_percent","backlog_messages",
    "schema_error_flag","external_error_flag","last_3_day_avg_volume",
    "last_7_day_error_rate","day_of_week"
]

latest = dfp.iloc[-1:]
X_latest = latest[features]
prob = model.predict_proba(X_latest)[0, 1]

st.write(f"Predicted failure probability: **{prob:.2f}**")

if prob >= 0.5:
    st.error("⚠️ This pipeline is likely to FAIL.")
else:
    st.success("✅ This pipeline is likely to SUCCEED.")

# -------------------------------------------
# Feature importance table
# -------------------------------------------
st.subheader("📌 Model Feature Importances")
importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
st.table(importances.reset_index().rename(columns={"index": "feature", 0: "importance"}))

# -------------------------------------------
# Recent Data Table
# -------------------------------------------
st.subheader("📅 Recent Data")
st.dataframe(dfp.reset_index(drop=True))
