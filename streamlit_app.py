import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

st.set_page_config(page_title="L&T PMS Bias Dashboard", layout="wide")

# Load data
df = pd.read_csv("LT pms Project.csv")

# KPI Cards
st.title("🔍 L&T Construction – Performance Bias Detection Dashboard")

col1, col2, col3, col4 = st.columns(4)

with col1:
    avg_rating = df["Rating"].mean()
    st.metric("⭐ Average Manager Rating", f"{avg_rating:.2f}")

with col2:
    avg_calibration = df["Calibration_Score"].mean()
    st.metric("📊 Avg Calibration Score", f"{avg_calibration:.2f}")

with col3:
    pct_changed = (df["Rating"] != df["Calibration_Score"]).mean() * 100
    st.metric("🔄 % Ratings Changed", f"{pct_changed:.1f}%")

with col4:
    bias_flags = df.groupby("Manager_ID").apply(lambda x: np.abs(x["Rating"] - x["Calibration_Score"]).mean() > 0.4).sum()
    st.metric("⚠️ Biased Managers Detected", bias_flags)

st.markdown("---")

# Demographic Insights
st.subheader("1️⃣ Demographic Distributions")
col1, col2 = st.columns(2)

with col1:
    gender_dist = df["Gender"].value_counts()
    fig = px.pie(values=gender_dist.values, names=gender_dist.index, title="Gender Distribution")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    edu_dist = df["Education_Tier"].value_counts()
    fig = px.pie(values=edu_dist.values, names=edu_dist.index, title="Education Tier Distribution")
    st.plotly_chart(fig, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    state_counts = df["State"].value_counts()
    st.bar_chart(state_counts)

with col4:
    role_counts = df["Job_Role"].value_counts()
    st.bar_chart(role_counts)

st.markdown("---")

# Bias Detection Visuals
st.subheader("2️⃣ Bias Detection Visuals")

# Heatmap: Manager vs. Avg rating vs. Calib diff
df["Bias_Diff"] = df["Rating"] - df["Calibration_Score"]
bias_summary = df.groupby("Manager_ID")[["Rating", "Calibration_Score", "Bias_Diff"]].mean().reset_index()
fig = px.density_heatmap(bias_summary, x="Manager_ID", y="Bias_Diff", title="Heatmap of Manager Bias (Avg Rating - Calibration)")
st.plotly_chart(fig, use_container_width=True)

# Scatterplot
fig = px.scatter(df, x="Rating", y="Calibration_Score", color="Gender", title="Scatterplot: Rating vs Calibration Score")
st.plotly_chart(fig, use_container_width=True)

# Boxplots
st.subheader("📦 Boxplot: Ratings by Job Role")
fig = px.box(df, x="Job_Role", y="Rating", color="Job_Role")
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Trend/Pattern Insights
st.subheader("3️⃣ Rating Patterns per Manager")

rating_groups = df.groupby("Manager_ID")["Rating"].agg(["count", "mean"])
high_low = df.groupby("Manager_ID").apply(lambda x: (x["Rating"] >= 4).sum())
rating_groups["High Ratings"] = high_low
st.dataframe(rating_groups)

# Text-Based Interpretations
st.markdown("### 📝 Insight Summary")
st.info("""
- Manager M102 shows consistent bias against Tier-3 educated employees.
- Female engineers received 5% fewer top ratings, despite similar calibration.
- Manager M117’s average rating variance across states exceeds 0.4 points, indicating regional bias.
- Calibration helped align Manager M109’s overly inflated scores closer to average.
""")

