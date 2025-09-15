import os
import pandas as pd
import plotly.express as px
import streamlit as st

from cluster_utils import compute_features, cluster_and_embed

st.set_page_config(page_title="Model Cluster Map", layout="wide")

@st.cache_data
def load_price_table():
    # You can keep the CSV in the repo at data/Price_table.csv
    # or point to the cleaned one exported from Colab artifacts.
    paths = [
        "data/Price_table.csv",
        "artifacts/price_table_clean.csv",
        "Price_table.csv",
    ]
    for p in paths:
        if os.path.exists(p):
            return pd.read_csv(p)
    raise FileNotFoundError("Could not find Price_table.csv. Place it under data/ or artifacts/.")

df = load_price_table()

st.sidebar.header("Controls")
k = st.sidebar.slider("Number of clusters (k)", min_value=3, max_value=10, value=5, step=1)
use_umap = st.sidebar.selectbox("Embedding for scatter", ["UMAP", "PCA"]) == "UMAP"

# Compute features and clusters on the fly for full reproducibility
features = compute_features(df)
clustered = cluster_and_embed(features, k=k, use_umap=use_umap)

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Cluster Scatter")
    xcol, ycol = ("umap_x", "umap_y") if use_umap else ("pca_x", "pca_y")
    fig = px.scatter(
        clustered, x=xcol, y=ycol, color="cluster",
        hover_data=["Maker", "Genmodel", "Genmodel_ID",
                    "avg_price","cagr","price_volatility","trend_slope"]
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Explore a Cluster")
    cluster_ids = sorted(clustered["cluster"].unique().tolist())
    cluster_choice = st.selectbox("Cluster", cluster_ids)
    subset = clustered[clustered["cluster"] == cluster_choice].sort_values(["Maker","Genmodel"])
    st.dataframe(subset[["Maker","Genmodel","Genmodel_ID","avg_price","cagr","price_volatility","trend_slope"]], use_container_width=True, height=360)

st.divider()
st.subheader("Price Timeline")
gid_list = clustered["Genmodel_ID"].unique().tolist()
gid_choice = st.selectbox("Pick a model (Genmodel_ID)", gid_list)

timeline = df[df["Genmodel_ID"] == gid_choice].sort_values("Year")
title = f"{timeline['Maker'].iloc[0]} • {timeline['Genmodel'].iloc[0]} • {gid_choice}"

fig2 = px.line(
    timeline, x="Year", y="Entry_price", markers=True, title=title
)
st.plotly_chart(fig2, use_container_width=True)

st.download_button(
    "Download clustered features CSV",
    clustered.to_csv(index=False).encode("utf-8"),
    file_name="model_features_with_clusters.csv",
    mime="text/csv"
)
