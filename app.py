import pandas as pd
import streamlit as st
from pathlib import Path

BASE = Path(__file__).parent        # folder containing app.py

st.set_page_config(page_title="Zomato Restaurant Segments", layout="wide")
st.title("🍽️ Zomato Hyderabad: Restaurant Segments")
st.caption("K-Means segmentation of 100 restaurants, with Gemini-generated segment analysis.")

@st.cache_data
def load_data():
    return pd.read_csv(BASE / "zomato_clusters.csv")

@st.cache_data
def load_analysis():
    try:
        text = open(BASE / "zomato_cluster_analysis.txt", encoding="utf-8").read()
    except FileNotFoundError:
        return {}
    sections = text.split("### Cluster ")[1:]
    return {s.split("\n")[0].split(":", 1)[1].strip(): s.split("\n", 1)[1].replace("---", "").strip()
            for s in sections}

df = load_data()
analysis = load_analysis()

# Sidebar filters
seg = st.sidebar.selectbox("Segment", sorted(df["Segment_Name"].unique()))
max_cost = st.sidebar.slider("Max cost for two (Rs.)", int(df["Cost"].min()),
                             int(df["Cost"].max()), int(df["Cost"].max()))
cuisine = st.sidebar.text_input("Cuisine contains (optional)")

sub = df[(df["Segment_Name"] == seg) & (df["Cost"] <= max_cost)]
if cuisine:
    sub = sub[sub["Cuisines"].str.contains(cuisine, case=False, na=False)]

# Segment summary
c1, c2, c3 = st.columns(3)
c1.metric("Restaurants shown", len(sub))
c2.metric("Average cost", f"Rs. {sub['Cost'].mean():.0f}" if len(sub) else "-")
c3.metric("Average rating", f"{sub['Avg_Rating'].mean():.2f}" if len(sub) else "-")

st.subheader("All segments: cost vs rating")
st.scatter_chart(df, x="Cost", y="Avg_Rating", color="Segment_Name")

st.subheader("Segment overview")
st.dataframe(df.groupby("Segment_Name").agg(Restaurants=("Name", "count"),
                                            Avg_Cost=("Cost", "mean"),
                                            Avg_Rating=("Avg_Rating", "mean")).round(2))

st.subheader(f"Restaurants in: {seg}")
st.dataframe(sub[["Name", "Cost", "Cuisines", "Avg_Rating"]].sort_values("Avg_Rating", ascending=False))

st.subheader("🤖 Gemini analysis of this segment")
st.markdown(analysis.get(seg, "Run the notebook's Gemini cell to generate zomato_cluster_analysis.txt."))