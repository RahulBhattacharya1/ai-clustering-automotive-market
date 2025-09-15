# Model Cluster Map (Pricing Personas)

Discover clusters of vehicle models based on their price behavior over time:
- Feature engineering per `Genmodel_ID` (trend slope, CAGR, volatility, range).
- K-Means clustering with adjustable k.
- UMAP/PCA scatter; click a model to view its price timeline.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
