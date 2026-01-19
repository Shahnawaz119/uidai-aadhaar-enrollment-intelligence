import streamlit as st
import pandas as pd

st.set_page_config(page_title="UIDAI Enrollment Intelligence", layout="wide")
st.title("UIDAI Aadhaar Enrollment Intelligence Platform")

df = pd.read_csv("data/uidai_final.csv")

required_cols = ["date", "state", "district", "total_enrollment", "anomaly"]
for col in required_cols:
    if col not in df.columns:
        st.error(f"Missing column: {col}")
        st.stop()

df["state"] = df["state"].astype(str)
df = df[df["state"].str.contains("[A-Za-z]", regex=True)]

df["risk"] = df["anomaly"].apply(lambda x: "High Risk" if x == -1 else "Normal")
df["risk_score"] = df["total_enrollment"] / df["total_enrollment"].max()

avg_enrollment = df["total_enrollment"].mean()
df["anomaly_reason"] = df["total_enrollment"].apply(
    lambda x: "Unusually High Enrollment" if x > avg_enrollment else "Normal Pattern"
)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

state = st.selectbox(
    "Select State",
    sorted(df["state"].unique())
)

filtered = df[df["state"] == state]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records", len(filtered))
col2.metric("High Risk Cases", (filtered["risk"] == "High Risk").sum())
col3.metric("Total Enrollment", int(filtered["total_enrollment"].sum()))

risk_percentage = round(
    (filtered["risk"] == "High Risk").mean() * 100, 2
)
col4.metric("High Risk %", f"{risk_percentage}%")

st.subheader("High Risk Enrollment Records")
high_risk_df = filtered[filtered["risk"] == "High Risk"]
st.dataframe(high_risk_df if len(high_risk_df) > 0 else filtered.head(0))

st.subheader("Top Risky Districts")
risky_districts = (
    high_risk_df
    .groupby("district")["total_enrollment"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
st.dataframe(risky_districts)

st.subheader("Search Enrollment Records by District")
search = st.text_input("Enter District Name")
if search:
    st.dataframe(
        filtered[filtered["district"].str.contains(search, case=False, na=False)]
    )

st.subheader("District-wise Enrollment")
chart_data = (
    filtered
    .groupby("district")["total_enrollment"]
    .sum()
    .sort_values(ascending=False)
)
st.bar_chart(chart_data)

st.subheader("Enrollment Trend Over Time")
trend = (
    filtered
    .groupby(df["date"].dt.to_period("M"))["total_enrollment"]
    .sum()
)
st.line_chart(trend)

st.subheader("Data Quality Summary")
c1, c2 = st.columns(2)
c1.metric("Missing Values", int(df.isnull().sum().sum()))
c2.metric("Duplicate Records", int(df.duplicated().sum()))

st.download_button(
    "Download State Report",
    filtered.to_csv(index=False),
    f"{state}_uidai_report.csv",
    "text/csv"
)
