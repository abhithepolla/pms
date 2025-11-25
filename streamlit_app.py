# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# -----------------------
# CONFIG
# -----------------------
st.set_page_config(page_title="L&T PMS Bias Dashboard", layout="wide")

# -----------------------
# DATA SOURCE
# -----------------------
# LOCAL path for development (your Colab / local file)
DATA_URL = "LT pms Project.csv"

# When you deploy to Streamlit Cloud, replace DATA_URL with the raw GitHub URL
# e.g. DATA_URL = "https://raw.githubusercontent.com/<your-user>/<repo>/main/LT_pms_cleaned.csv"

@st.cache_data
def load_data(path=DATA_URL):
    df = pd.read_csv(path)
    # standardize column names (strip spaces)
    df.columns = [c.strip() for c in df.columns]
    # ensure numeric
    for col in ["Rating","Calibration_Score","Appearance_Score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # derived
    if "Calibration_Score" in df.columns and "Rating" in df.columns:
        df["Rating_Diff"] = df["Rating"] - df["Calibration_Score"]
    else:
        df["Rating_Diff"] = np.nan
    return df

df = load_data()

# -----------------------
# UTILS: manager stats & bias measures
# -----------------------
@st.cache_data
def compute_manager_metrics(df):
    mgr = df.groupby("Manager_ID").agg(
        n_reports=("Employee_ID","count"),
        AvgRating=("Rating","mean"),
        AvgCalibration=("Calibration_Score","mean"),
        AvgDiff=("Rating_Diff","mean")
    ).reset_index()

    overall_mean = df["Rating"].mean()
    overall_sd = df["Rating"].std(ddof=0)
    mgr["z_mean"] = (mgr["AvgRating"] - overall_mean) / (overall_sd if overall_sd!=0 else 1)

    # GenderBias: female avg - male avg (manager agnostic)
    # We'll compute per-manager gender diff later using pivot
    return mgr

mgr_stats = compute_manager_metrics(df)

# per-manager, per-segment aggregations (for matrix-like checks)
mgr_gender = df.pivot_table(index="Manager_ID", columns="Gender", values="Rating", aggfunc="mean").reset_index()
mgr_gender.columns.name = None
mgr_state = df.pivot_table(index="Manager_ID", columns="State", values="Rating", aggfunc="mean").reset_index()
mgr_tier = df.pivot_table(index="Manager_ID", columns="Education_Tier", values="Rating", aggfunc="mean").reset_index()
mgr_job = df.pivot_table(index="Manager_ID", columns="Job_Role", values="Rating", aggfunc="mean").reset_index()

# helper function to compute bias measures quickly
def compute_bias_measures(df):
    measures = []
    managers = df["Manager_ID"].unique()
    for m in managers:
        sub = df[df["Manager_ID"]==m]
        avg_mgr = sub["Rating"].mean()
        # gender bias = female - male (within that manager)
        male_mean = sub[sub["Gender"]=="Male"]["Rating"].mean()
        female_mean = sub[sub["Gender"]=="Female"]["Rating"].mean()
        gender_bias = (female_mean - male_mean) if (not np.isnan(female_mean) and not np.isnan(male_mean)) else np.nan
        # tier1 bias = avg of tier1 - avg of others
        t1 = sub[sub["Education_Tier"]=="Tier-1"]["Rating"].mean()
        others = sub[sub["Education_Tier"]!="Tier-1"]["Rating"].mean()
        tier1_bias = (t1 - others) if (not np.isnan(t1) and not np.isnan(others)) else np.nan
        # HR bias
        hr_avg = sub[sub["Job_Role"]=="HR"]["Rating"].mean()
        nonhr_avg = sub[sub["Job_Role"]!="HR"]["Rating"].mean()
        hr_bias = (hr_avg - nonhr_avg) if (not np.isnan(hr_avg) and not np.isnan(nonhr_avg)) else np.nan
        # calibration divergence
        calib_diff = (sub["Rating"] - sub["Calibration_Score"]).mean() if ("Calibration_Score" in sub.columns) else np.nan
        measures.append({
            "Manager_ID": m,
            "n_reports": len(sub),
            "AvgRating": round(avg_mgr,3),
            "GenderBias": round(gender_bias,3) if not np.isnan(gender_bias) else np.nan,
            "Tier1Bias": round(tier1_bias,3) if not np.isnan(tier1_bias) else np.nan,
            "HRBias": round(hr_bias,3) if not np.isnan(hr_bias) else np.nan,
            "CalibDiff": round(calib_diff,3) if not np.isnan(calib_diff) else np.nan
        })
    return pd.DataFrame(measures)

mgr_bias_df = compute_bias_measures(df)

# -----------------------
# UI: Sidebar filters
# -----------------------
st.sidebar.header("Filters")
selected_manager = st.sidebar.selectbox("Manager (All shows global)", ["All"] + sorted(df["Manager_ID"].dropna().unique().tolist()))
state_filter = st.sidebar.multiselect("State (multi)", sorted(df["State"].dropna().unique().tolist()), default=None)
gender_filter = st.sidebar.multiselect("Gender", sorted(df["Gender"].dropna().unique().tolist()), default=None)
tier_filter = st.sidebar.multiselect("Education Tier", sorted(df["Education_Tier"].dropna().unique().tolist()), default=None)
role_filter = st.sidebar.multiselect("Job Role", sorted(df["Job_Role"].dropna().unique().tolist()), default=None)

df_f = df.copy()
if selected_manager != "All":
    df_f = df_f[df_f["Manager_ID"]==selected_manager]
if state_filter:
    df_f = df_f[df_f["State"].isin(state_filter)]
if gender_filter:
    df_f = df_f[df_f["Gender"].isin(gender_filter)]
if tier_filter:
    df_f = df_f[df_f["Education_Tier"].isin(tier_filter)]
if role_filter:
    df_f = df_f[df_f["Job_Role"].isin(role_filter)]

# -----------------------
# Header + KPIs
# -----------------------
st.title("L&T Construction — PMS Bias Detection")
st.markdown("Interactive dashboard to detect manager-level biases across gender, state, education tier and job role.")

c1,c2,c3,c4 = st.columns(4)
c1.metric("Total employees", f"{len(df_f)}")
c2.metric("Avg Rating", f"{df_f['Rating'].mean():.2f}" if "Rating" in df_f else "N/A")
c3.metric("Avg Calibration", f"{df_f['Calibration_Score'].mean():.2f}" if "Calibration_Score" in df_f else "N/A")
c4.metric("Avg Rating Diff", f"{df_f['Rating_Diff'].mean():.2f}")

st.markdown("---")

# -----------------------
# Visual 1: Manager Bias Summary table
# -----------------------
st.subheader("Manager Bias Summary")
# show global manager bias but allow sorting/filtering
mgr_display = mgr_bias_df.copy()
mgr_display = mgr_display.sort_values("GenderBias", ascending=False)
st.dataframe(mgr_display, height=280)

# -----------------------
# Visual 2: Manager vs Gender matrix
# -----------------------
st.subheader("Manager vs Segment (Avg Rating)")
colA, colB = st.columns([2,1])

with colA:
    st.markdown("**Matrix by Gender**")
    mat = df.pivot_table(index="Manager_ID", columns="Gender", values="Rating", aggfunc="mean").fillna(0)
    mat = mat.reset_index()
    fig = px.imshow(mat.set_index("Manager_ID").T, aspect="auto",
                    labels=dict(x="Manager", y="Gender", color="Avg Rating"),
                    color_continuous_scale="blues", origin="lower")
    st.plotly_chart(fig, use_container_width=True)

with colB:
    st.markdown("**Matrix by Education Tier**")
    mat2 = df.pivot_table(index="Manager_ID", columns="Education_Tier", values="Rating", aggfunc="mean").fillna(0)
    mat2 = mat2.reset_index()
    fig2 = px.imshow(mat2.set_index("Manager_ID").T, aspect="auto",
                     labels=dict(x="Manager", y="Education Tier", color="Avg Rating"),
                     color_continuous_scale="teal")
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# -----------------------
# Visual 3: State chart with manager slicer
# -----------------------
st.subheader("Avg Rating by State (use Manager filter to see manager-specific patterns)")
fig_state = px.bar(df_f.groupby("State").Rating.mean().reset_index().sort_values("Rating", ascending=False),
                   x="State", y="Rating", text_auto=".2f", title="AvgRating by State")
st.plotly_chart(fig_state, use_container_width=True)

# -----------------------
# Visual 4: Tier & Job role breakdown
# -----------------------
st.subheader("Avg by Education Tier and Job Role")
c1,c2 = st.columns(2)
with c1:
    fig_t = px.bar(df_f.groupby("Education_Tier").Rating.mean().reset_index().sort_values("Rating", ascending=False),
                   x="Education_Tier", y="Rating", text_auto=".2f", title="AvgRating by Education Tier")
    st.plotly_chart(fig_t, use_container_width=True)
with c2:
    fig_r = px.bar(df_f.groupby("Job_Role").Rating.mean().reset_index().sort_values("Rating", ascending=False),
                   x="Job_Role", y="Rating", text_auto=".2f", title="AvgRating by Job Role")
    st.plotly_chart(fig_r, use_container_width=True)

st.markdown("---")

# -----------------------
# Visual 5: Calibration scatter
# -----------------------
st.subheader("Calibration difference (Rating - Calibration)")
fig_sc = px.scatter(df_f, x="Calibration_Score", y="Rating_Diff", color="Manager_ID",
                    hover_data=["Employee_ID","Manager_ID","State","Gender"], title="Calibration Score vs Rating Diff")
st.plotly_chart(fig_sc, use_container_width=True)

st.markdown("---")

# -----------------------
# Download filtered data
# -----------------------
st.subheader("Download filtered data")
csv = df_f.to_csv(index=False).encode("utf-8")
st.download_button("Download filtered CSV", csv, "lt_filtered.csv", "text/csv")

# -----------------------
# Interpretation notes
# -----------------------
st.subheader("How to read these outputs")
st.markdown("""
- **Manager Bias Summary** table lists each manager and shows three bias measures:
  - **GenderBias** = (Female avg - Male avg) for that manager. Positive means manager favors females.
  - **Tier1Bias** = (Tier-1 avg - others) for that manager.
  - **HRBias** = (HR avg - others) for that manager.
  - **CalibDiff** = average(Rating - Calibration) — positive means overrating relative to calibration.
- Use the filters (left) to focus on particular managers, states, roles or education tiers.
- Flags: investigate managers with |bias| > 0.3 or CalibDiff > 0.5 (recommended thresholds).
""")
