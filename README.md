# Subcluster explorer

Interactive Streamlit app to select cell types, subcluster them across Leiden
resolutions, run marker-gene DE with adjustable thresholds, and export
UMAPs, matrix plots, dot plots, heatmaps and tables.

## Run locally
```bash
pip install -r requirements.txt
streamlit run subcluster_app.py
```

## Data
The app loads `data/macrophages_app.h5ad` by default (change the path in the sidebar).
Required in the h5ad: `obsm["X_scVI"]`, `obsm["X_umap"]`, log-normalised `X`,
and a cell type column in `obs` (`cell_type` or `merged_cell_type`).

Data are private and must not be shared outside the project.
