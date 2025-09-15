import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import umap

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    def cagr(fy, ly, fp, lp):
        years = ly - fy
        if years <= 0 or fp <= 0 or lp <= 0:
            return 0.0
        return (lp / fp) ** (1.0 / years) - 1.0

    def trend_slope(years, prices):
        if len(years) < 2:
            return 0.0
        try:
            a, b = np.polyfit(years, prices, deg=1)
            return float(a)
        except np.linalg.LinAlgError:
            return 0.0

    def price_jump_ratio(prices):
        if len(prices) < 2:
            return 0.0
        diffs = np.abs(np.diff(prices))
        med = np.median(prices)
        if med <= 0:
            return 0.0
        return float(np.max(diffs) / med)

    rows = []
    for gid, g in df.sort_values(["Genmodel_ID", "Year"]).groupby("Genmodel_ID"):
        maker = g["Maker"].iloc[0] if "Maker" in g.columns else None
        genmodel = g["Genmodel"].iloc[0] if "Genmodel" in g.columns else None

        years = g["Year"].to_numpy()
        prices = g["Entry_price"].to_numpy()

        fy, ly = int(years.min()), int(years.max())
        fp, lp = float(prices[years.argmin()]), float(prices[years.argmax()])

        feats = {
            "Genmodel_ID": gid,
            "Maker": maker,
            "Genmodel": genmodel,
            "n_years": len(np.unique(years)),
            "year_span": ly - fy,
            "avg_price": float(np.mean(prices)),
            "median_price": float(np.median(prices)),
            "price_volatility": float(np.std(prices, ddof=1)) if len(prices) > 1 else 0.0,
            "price_range": float(np.max(prices) - np.min(prices)),
            "min_year": fy,
            "max_year": ly,
            "first_price": fp,
            "last_price": lp,
            "cagr": float(cagr(fy, ly, fp, lp)),
            "trend_slope": float(trend_slope(years, prices)),
            "max_jump_ratio": float(price_jump_ratio(prices)),
        }
        rows.append(feats)

    features = pd.DataFrame(rows)
    features = features[features["n_years"] >= 2].reset_index(drop=True)
    return features

def cluster_and_embed(features: pd.DataFrame, k: int = 5, use_umap: bool = True):
    feature_cols = [
        "avg_price", "median_price", "price_volatility",
        "price_range", "year_span", "cagr",
        "trend_slope", "max_jump_ratio"
    ]
    X = features[feature_cols].fillna(0.0).to_numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    p2 = pca.fit_transform(X_scaled)

    if use_umap:
        um = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.2, random_state=42)
        u2 = um.fit_transform(X_scaled)
        emb = pd.DataFrame({"umap_x": u2[:,0], "umap_y": u2[:,1]})
    else:
        emb = pd.DataFrame({"umap_x": p2[:,0], "umap_y": p2[:,1]})

    out = features.copy()
    out["cluster"] = labels
    out["pca_x"] = p2[:, 0]
    out["pca_y"] = p2[:, 1]
    out["umap_x"] = emb["umap_x"]
    out["umap_y"] = emb["umap_y"]
    return out
