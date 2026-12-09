"""
Subcluster explorer: choose cell types, subcluster across Leiden resolutions,
run DE with your own thresholds, and draw matrixplots / dotplots / heatmaps.

Run on your Mac:
    conda activate scRNAseq_env
    pip install streamlit leidenalg igraph        # once
    streamlit run subcluster_app.py
"""

import io
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import streamlit as st

DEFAULT_PATH = "M1_macrophages_app.h5ad"
QC_CANDIDATES = ["n_genes_by_counts", "total_counts", "pct_counts_mt", "pct_counts_ribo",
                 "n_genes", "n_counts", "doublet_score", "scrublet_score"]

st.set_page_config(page_title="Subcluster explorer", layout="wide")
sc.settings.verbosity = 0
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42})


# ============================================================
# Helpers
# ============================================================

@st.cache_resource(show_spinner="Loading h5ad file…")
def load_adata(path: str):
    return sc.read_h5ad(path)


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s))


def show_fig(fig, name, key):
    """Show a figure in the app with a 300 dpi PNG and a PDF download."""
    st.pyplot(fig)
    c1, c2, _ = st.columns([1, 1, 6])
    for col, fmt in ((c1, "png"), (c2, "pdf")):
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=300, bbox_inches="tight")
        col.download_button(f"⬇ {fmt.upper()}", buf.getvalue(), f"{safe(name)}.{fmt}",
                            key=f"{key}_{fmt}")
    plt.close(fig)


def dataframe(df, **kwargs):
    """st.dataframe at full width on old and new Streamlit versions."""
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except (TypeError, Exception):
        st.dataframe(df, use_container_width=True, **kwargs)


def show_table(df, name, key, **kwargs):
    dataframe(df, **kwargs)
    st.download_button("⬇ CSV", df.to_csv(index=False).encode(), f"{safe(name)}.csv",
                       key=f"{key}_csv")


def leiden(ad, res, key):
    try:
        sc.tl.leiden(ad, resolution=res, key_added=key, flavor="igraph",
                     n_iterations=2, directed=False, random_state=0)
    except TypeError:
        sc.tl.leiden(ad, resolution=res, key_added=key, random_state=0)


def rkey(res):
    return f"sub_leiden_{str(res).replace('.', '_')}"


def palette(n):
    from scanpy.plotting import palettes
    return (palettes.default_20 if n <= 20 else
            palettes.default_28 if n <= 28 else palettes.default_102)[:n]


def umap_scatter(coords, labels, title, highlight=None, ncol_legend=None, size=None):
    """Fast matplotlib UMAP for many cells. `highlight`: categories to colour, rest grey."""
    labels = pd.Series(labels).astype(str).to_numpy()
    cats = sorted(pd.unique(labels), key=lambda x: (len(x), x)) if highlight is None else list(highlight)
    colors = dict(zip(cats, palette(len(cats))))
    size = size or max(0.3, min(6, 40000 / len(labels)))

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=110)
    grey = ~np.isin(labels, cats)
    if grey.any():
        ax.scatter(coords[grey, 0], coords[grey, 1], s=size * 0.6, c="#dddddd",
                   linewidths=0, rasterized=True)
    idx = np.flatnonzero(~grey)
    idx = idx[np.random.default_rng(0).permutation(len(idx))]
    ax.scatter(coords[idx, 0], coords[idx, 1], s=size, linewidths=0, rasterized=True,
               c=[colors[l] for l in labels[idx]])

    if highlight is None:  # cluster numbers on the plot
        import matplotlib.patheffects as pe
        for c in cats:
            x, y = np.median(coords[labels == c], axis=0)
            ax.text(x, y, c, fontsize=9, weight="bold", ha="center", va="center",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])

    counts = pd.Series(labels).value_counts()
    handles = [plt.Line2D([0], [0], marker="o", ls="", markersize=6, markeredgewidth=0,
                          markerfacecolor=colors[c],
                          label=f"{c} (n={counts.get(c, 0):,})") for c in cats]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              fontsize=8, ncol=ncol_legend or (1 if len(cats) <= 16 else 2))
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig


# ============================================================
# Sidebar: data and selection
# ============================================================

st.sidebar.title("Subcluster explorer")
# --- Dataset picker: every .h5ad next to the app or in data/ ---
APP_DIR = Path(__file__).parent
data_files = sorted({*APP_DIR.glob("*.h5ad"), *APP_DIR.glob("data/*.h5ad")})

if data_files:
    path = str(st.sidebar.selectbox(
        "Dataset",
        data_files,
        format_func=lambda p: p.stem.replace("_app", "").replace("_", " "),  # "M1 macrophages"
    ))
else:
    path = st.sidebar.text_input("h5ad file", DEFAULT_PATH)
    if not Path(path).exists():
        st.error(f"File not found: {path}")
        st.stop()

# Clear old results when the dataset changes
if st.session_state.get("dataset") != path:
    for k in ("sub", "sub_sig", "resolutions", "res", "deg"):
        st.session_state.pop(k, None)
    st.session_state["dataset"] = path

adata = load_adata(path)

obs_cat = [c for c in adata.obs.columns
           if adata.obs[c].dtype.name in ("category", "object") and adata.obs[c].nunique() < 500]
ct_col = st.sidebar.selectbox(
    "Cell type column", obs_cat,
    index=obs_cat.index("merged_cell_type") if "merged_cell_type" in obs_cat else 0)
all_types = sorted(adata.obs[ct_col].astype(str).unique())
types = st.sidebar.multiselect("Cell types", all_types, default=all_types)

none = "(none)"
group_col = st.sidebar.selectbox(
    "Condition column", [none] + obs_cat,
    index=(obs_cat.index("phenotype") + 1) if "phenotype" in obs_cat else 0)
sample_guess = next((c for c in ("sample", "sample_id", "donor", "patient", "orig.ident")
                     if c in obs_cat), None)
sample_col = st.sidebar.selectbox(
    "Sample column", [none] + obs_cat,
    index=(obs_cat.index(sample_guess) + 1) if sample_guess else 0)
group_col = None if group_col == none else group_col
sample_col = None if sample_col == none else sample_col
# Ignore a selection that does not exist in this dataset
group_col = group_col if group_col in adata.obs.columns else None
sample_col = sample_col if sample_col in adata.obs.columns else None

use_raw = st.sidebar.checkbox("Use adata.raw for DE and plots", value=False,
                              disabled=adata.raw is None,
                              help="Off = adata.X (log-normalised in your object).")
use_raw = bool(use_raw and adata.raw is not None)

st.sidebar.caption(f"{adata.n_obs:,} cells · {adata.n_vars:,} genes")
if not types:
    st.info("Choose at least one cell type in the sidebar.")
    st.stop()

mask = adata.obs[ct_col].astype(str).isin(types).to_numpy()
selection_sig = (path, ct_col, tuple(types))

tab_over, tab_sub, tab_deg, tab_gene = st.tabs(
    ["1 · Overview", "2 · Subclustering", "3 · Markers (DE)", "4 · Gene explorer"])


# ============================================================
# 1. Overview
# ============================================================

with tab_over:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected cells", f"{mask.sum():,}")
    m2.metric("% of dataset", f"{mask.mean() * 100:.1f}%")
    m3.metric("Cell types", len(types))
    if sample_col and sample_col in adata.obs.columns:
        m4.metric("Samples", int(adata.obs[sample_col][mask].nunique()))

    if "X_umap" in adata.obsm:
        labels = np.where(mask, adata.obs[ct_col].astype(str), "Other")
        fig = umap_scatter(adata.obsm["X_umap"], labels,
                           f"Selected cell types on the full UMAP (n = {mask.sum():,})",
                           highlight=types)
        show_fig(fig, "overview_umap", "ov_umap")

    obs = adata.obs.loc[mask]
    st.subheader("Cell counts")
    if group_col:
        ct = pd.crosstab(obs[ct_col].astype(str), obs[group_col].astype(str),
                         margins=True, margins_name="Total")
        pct = (pd.crosstab(obs[ct_col].astype(str), obs[group_col].astype(str),
                           normalize="columns") * 100).round(1)
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Number of cells")
            show_table(ct.reset_index(), "counts_by_condition", "ov_ct")
        with c2:
            st.caption(f"% of selected cells within each {group_col}")
            show_table(pct.reset_index(), "pct_by_condition", "ov_pct")
    else:
        show_table(obs[ct_col].astype(str).value_counts().rename_axis(ct_col)
                   .reset_index(name="n_cells"), "counts", "ov_ct")

    if sample_col:
        with st.expander("Counts per sample"):
            cols = [sample_col] + ([group_col] if group_col else [])
            ps = pd.crosstab([obs[c].astype(str) for c in cols], obs[ct_col].astype(str))
            show_table(ps.reset_index(), "counts_per_sample", "ov_ps")

    qc = [c for c in QC_CANDIDATES if c in adata.obs]
    if qc:
        st.subheader("QC metrics")
        summ = obs.groupby(obs[ct_col].astype(str))[qc].agg(["median", "mean"]).round(2)
        summ.columns = [f"{a} ({b})" for a, b in summ.columns]
        show_table(summ.reset_index(), "qc_metrics", "ov_qc")
        sub_tmp = adata[mask]
        fig = sc.pl.violin(sub_tmp, qc[:3], groupby=ct_col, rotation=45, stripplot=False,
                           multi_panel=False, show=False)
        show_fig(plt.gcf(), "qc_violins", "ov_qcv")


# ============================================================
# 2. Subclustering
# ============================================================

with tab_sub:
    emb_opts = [k for k in adata.obsm.keys() if "umap" not in k.lower() and "tsne" not in k.lower()]
    with st.form("sub_form"):
        c1, c2, c3 = st.columns(3)
        emb = c1.selectbox("Embedding for neighbours", emb_opts + ["recompute PCA"],
                           index=emb_opts.index("X_scVI") if "X_scVI" in emb_opts else 0)
        n_neighbors = c2.slider("n_neighbors", 5, 50, 15)
        umap_mode = c3.radio("UMAP", ["Recompute on subset", "Keep original coordinates"])
        resolutions = st.multiselect(
            "Leiden resolutions", [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0],
            default=[0.1, 0.2, 0.3, 0.5, 0.8, 1.0])
        run_sub = st.form_submit_button("▶ Run subclustering", type="primary")

    if run_sub:
        with st.spinner("Building neighbour graph and clustering…"):
            sub = adata[mask].copy()
            if emb == "recompute PCA":
                sc.pp.highly_variable_genes(sub, n_top_genes=2000)
                sc.pp.pca(sub, n_comps=30)
                rep = "X_pca"
            else:
                rep = emb
            sc.pp.neighbors(sub, use_rep=rep, n_neighbors=min(n_neighbors, sub.n_obs - 1))
            if umap_mode.startswith("Recompute"):
                sc.tl.umap(sub, random_state=0)
            for r in sorted(resolutions):
                leiden(sub, r, rkey(r))
            st.session_state.update(sub=sub, sub_sig=selection_sig,
                                    resolutions=sorted(resolutions), deg=None)

    sub = st.session_state.get("sub")
    if sub is None:
        st.info("Set the options and press **Run subclustering**.")
    else:
        if st.session_state.get("sub_sig") != selection_sig:
            st.warning("The cell type selection changed. These results are for the previous "
                       "selection; press Run again to update.")
        res_list = st.session_state["resolutions"]

        st.subheader("Clusters per resolution")
        st.dataframe(pd.DataFrame({"resolution": res_list,
                                   "n_clusters": [sub.obs[rkey(r)].nunique() for r in res_list]}).T)

        with st.expander("All resolutions side by side", expanded=False):
            sc.pl.umap(sub, color=[rkey(r) for r in res_list],
                       title=[f"res {r} · {sub.obs[rkey(r)].nunique()} clusters" for r in res_list],
                       ncols=3, frameon=False, legend_loc="on data", legend_fontsize=8,
                       legend_fontoutline=2, wspace=0.25, show=False)
            show_fig(plt.gcf(), "umap_all_resolutions", "sub_grid")

        res = st.select_slider("Resolution to inspect", options=res_list,
                               value=st.session_state.get("res", res_list[len(res_list) // 2])
                               if st.session_state.get("res") in res_list else res_list[0])
        st.session_state["res"] = res
        key = rkey(res)

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = umap_scatter(sub.obsm["X_umap"], sub.obs[key],
                               f"{', '.join(types)} · resolution {res} · "
                               f"{sub.obs[key].nunique()} clusters (n = {sub.n_obs:,})")
            show_fig(fig, f"umap_res{res}", "sub_umap")
        with c2:
            n = sub.obs[key].value_counts().sort_index(key=lambda s: s.astype(int))
            sizes = pd.DataFrame({"cluster": n.index, "n_cells": n.values,
                                  "% of subset": (n.values / sub.n_obs * 100).round(1)})
            if group_col:
                comp = (pd.crosstab(sub.obs[key], sub.obs[group_col].astype(str),
                                    normalize="index") * 100).round(1)
                sizes = sizes.merge(comp.add_prefix("% ").reset_index()
                                    .rename(columns={key: "cluster"}), on="cluster")
            show_table(sizes, f"cluster_sizes_res{res}", "sub_sizes", hide_index=True)

        if group_col or sample_col:
            qc_cols = [c for c in (group_col, sample_col) if c]
            sc.pl.umap(sub, color=qc_cols, frameon=False, wspace=0.4, show=False,
                       legend_fontsize=7)
            with st.expander("QC: condition / sample on the subcluster UMAP"):
                show_fig(plt.gcf(), "umap_qc", "sub_qc")

        with st.expander("Save subset with cluster labels (.h5ad)"):
            out = st.text_input("Output file",
                                str(Path(path).parent / f"subset_{safe('_'.join(types))}.h5ad"))
            if st.button("Save h5ad"):
                sub.write_h5ad(out)
                st.success(f"Saved {out}")


# ============================================================
# 3. Markers (DE)
# ============================================================

def deg_tab():
    sub = st.session_state.get("sub")
    if sub is None:
        st.info("Run subclustering first (tab 2).")
        return
    res = st.session_state.get("res", st.session_state["resolutions"][0])
    key = rkey(res)
    st.caption(f"Clusters from resolution **{res}** ({sub.obs[key].nunique()} clusters). "
               "Change the resolution in tab 2.")

    with st.form("deg_form"):
        c1, c2, c3, c4 = st.columns(4)
        method = c1.selectbox("Test", ["wilcoxon", "t-test", "t-test_overestim_var"])
        padj_thr = c2.number_input("Max adjusted p", 0.0, 1.0, 0.05, 0.01, format="%.3f")
        lfc_thr = c3.number_input("Min log2FC", 0.0, 10.0, 1.0, 0.25)
        pct_thr = c4.number_input("Min % cells expressing (in cluster)", 0.0, 100.0, 10.0, 5.0)
        c5, c6, c7 = st.columns(3)
        n_top = c5.number_input("Top genes per cluster (plots)", 1, 100, 10)
        min_cells = c6.number_input("Min cells per cluster to test", 2, 500, 10)
        rank_by = c7.selectbox("Rank top genes by", ["scores", "logfoldchanges", "pvals_adj"])
        run_deg = st.form_submit_button("▶ Run DE", type="primary")

    if run_deg:
        counts = sub.obs[key].value_counts()
        cats = list(sub.obs[key].cat.categories)
        valid = [g for g in cats if counts[g] >= min_cells]
        skipped = {g: int(counts[g]) for g in cats if counts[g] < min_cells}
        if len(valid) < 2:
            st.error("Fewer than 2 clusters pass the minimum size.")
            return
        with st.spinner(f"Running {method} on {sub.n_obs:,} cells…"):
            sc.tl.rank_genes_groups(sub, groupby=key, groups=valid, reference="rest",
                                    method=method, use_raw=use_raw, pts=True,
                                    key_added="app_de")
            df = sc.get.rank_genes_groups_df(sub, group=None, key="app_de")
        if "group" not in df:
            df.insert(0, "group", valid[0])
        df = df.rename(columns={"names": "gene", "logfoldchanges": "log2FC"})
        if "pct_nz_group" in df:
            df["pct_in_cluster"] = (df.pop("pct_nz_group") * 100).round(1)
            df["pct_in_rest"] = (df.pop("pct_nz_reference") * 100).round(1)
        st.session_state["deg"] = dict(df=df, res=res, skipped=skipped, valid=valid,
                                       sig=(selection_sig, res, use_raw))

    deg = st.session_state.get("deg")
    if not deg or deg["res"] != res:
        st.info("Set the thresholds and press **Run DE**.")
        return

    df = deg["df"]
    filt = df[(df["pvals_adj"] < padj_thr) & (df["log2FC"] > lfc_thr)]
    if "pct_in_cluster" in filt:
        filt = filt[filt["pct_in_cluster"] >= pct_thr]
    asc = rank_by == "pvals_adj"
    filt = filt.sort_values(["group", rank_by], ascending=[True, asc])
    if deg["skipped"]:
        st.warning(f"Clusters not tested (too few cells): {deg['skipped']}")

    per_cl = filt.groupby("group").size().reindex(deg["valid"], fill_value=0)
    st.subheader("Significant up-regulated genes per cluster")
    st.bar_chart(per_cl)

    top = {g: filt.loc[filt["group"] == g, "gene"].head(n_top).tolist() for g in deg["valid"]}
    top = {g: v for g, v in top.items() if v}
    genes, seen = [], set()
    for g, v in top.items():
        for x in v:
            if x not in seen:
                genes.append(x); seen.add(x)

    st.subheader("Marker table")
    cl_pick = st.multiselect("Show clusters", deg["valid"], default=deg["valid"])
    show_table(filt[filt["group"].isin(cl_pick)].round(4),
               f"markers_res{res}_padj{padj_thr}_lfc{lfc_thr}", "deg_tbl",
               hide_index=True, height=350)
    st.download_button("⬇ Full unfiltered DE table (CSV)", df.to_csv(index=False).encode(),
                       f"DE_all_res{res}.csv", key="deg_all")

    if not genes:
        st.warning("No genes pass these thresholds. Lower the log2FC or p-value cut-off.")
        return

    st.subheader(f"Plots · top {n_top} genes per cluster · {len(genes)} unique genes")
    plots = st.multiselect("Plot types", ["Matrix plot", "Dot plot", "Heatmap",
                                          "Stacked violin", "Volcano"],
                           default=["Matrix plot", "Dot plot"])
    swap = st.checkbox("Genes as rows (better for many genes)", value=True)
    row_h = 0.17
    h = min(max(4, len(genes) * row_h), 60) if swap else 5
    w = max(5, sub.obs[key].nunique() * 0.45 + 3) if swap else max(8, len(genes) * 0.25)
    common = dict(var_names=top, groupby=key, use_raw=use_raw, standard_scale="var",
                  swap_axes=swap, show=False, return_fig=True)
    gene_fs = 8 if len(genes) <= 60 else 6 if len(genes) <= 150 else 5

    def style(p):
        p.make_figure()
        ax = p.get_axes()["mainplot_ax"]
        ax.tick_params(axis="y" if swap else "x", labelsize=gene_fs, length=0)
        return ax.figure

    if "Matrix plot" in plots:
        st.markdown("**Matrix plot** (mean expression, scaled per gene)")
        p = sc.pl.matrixplot(sub, cmap="plasma", figsize=(w, h),
                             colorbar_title="Scaled\nexpression", **common)
        show_fig(style(p), f"matrixplot_res{res}", "pl_mx")

    if "Dot plot" in plots:
        st.markdown("**Dot plot** (colour = scaled mean, size = % expressing)")
        p = sc.pl.dotplot(sub, cmap="Reds", figsize=(w, h), **common)
        show_fig(style(p), f"dotplot_res{res}", "pl_dot")

    if "Stacked violin" in plots:
        st.markdown("**Stacked violin**")
        p = sc.pl.stacked_violin(sub, cmap="Blues", figsize=(w, h), **common)
        show_fig(style(p), f"stacked_violin_res{res}", "pl_sv")

    if "Heatmap" in plots:
        st.markdown("**Heatmap** (single cells, scaled per gene)")
        axes = sc.pl.heatmap(sub, var_names=top, groupby=key, use_raw=use_raw,
                             standard_scale="var", cmap="viridis", swap_axes=swap,
                             show_gene_labels=len(genes) <= 150, dendrogram=False,
                             figsize=(max(8, w * 1.5), h), show=False)
        show_fig(axes["heatmap_ax"].figure, f"heatmap_res{res}", "pl_hm")

    if "Volcano" in plots:
        cl = st.selectbox("Cluster for volcano plot", deg["valid"])
        d = df[df["group"] == cl].copy()
        d["-log10 padj"] = -np.log10(d["pvals_adj"].clip(lower=1e-300))
        sig = (d["pvals_adj"] < padj_thr) & (d["log2FC"].abs() > lfc_thr)
        fig, ax = plt.subplots(figsize=(6, 5), dpi=110)
        ax.scatter(d.loc[~sig, "log2FC"], d.loc[~sig, "-log10 padj"], s=4, c="#cccccc",
                   linewidths=0, rasterized=True)
        ax.scatter(d.loc[sig, "log2FC"], d.loc[sig, "-log10 padj"], s=6, linewidths=0,
                   c=np.where(d.loc[sig, "log2FC"] > 0, "#c0392b", "#2c7fb8"))
        for _, r in d[sig].nlargest(12, "-log10 padj").iterrows():
            ax.annotate(r["gene"], (r["log2FC"], r["-log10 padj"]), fontsize=7,
                        xytext=(3, 2), textcoords="offset points")
        ax.axvline(lfc_thr, ls="--", lw=0.6, c="k"); ax.axvline(-lfc_thr, ls="--", lw=0.6, c="k")
        ax.axhline(-np.log10(padj_thr), ls="--", lw=0.6, c="k")
        ax.set_xlabel("log2 fold change (cluster vs rest)"); ax.set_ylabel("-log10 adjusted p")
        ax.set_title(f"Cluster {cl} vs rest · resolution {res}")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        show_fig(fig, f"volcano_res{res}_cluster{cl}", "pl_vol")


with tab_deg:
    deg_tab()


# ============================================================
# 4. Gene explorer
# ============================================================

def gene_tab():
    sub = st.session_state.get("sub")
    if sub is None:
        st.info("Run subclustering first (tab 2).")
        return
    res = st.session_state.get("res", st.session_state["resolutions"][0])
    key = rkey(res)
    universe = sub.raw.var_names if (use_raw and sub.raw is not None) else sub.var_names
    raw_in = st.text_input("Genes (comma or space separated)", "CD68, CD163, MRC1, IL1B, CXCL10")
    req = [g for g in re.split(r"[,\s]+", raw_in.strip()) if g]
    found = [g for g in req if g in universe]
    missing = [g for g in req if g not in universe]
    if missing:
        st.warning(f"Not found: {', '.join(missing)}")
    if found:
        sc.pl.umap(sub, color=found, use_raw=use_raw, cmap="Reds", ncols=3, frameon=False,
                   vmax="p99", show=False)
        show_fig(plt.gcf(), "gene_umaps", "ge_umap")
        sc.pl.violin(sub, found, groupby=key, use_raw=use_raw, stripplot=False,
                     rotation=0, multi_panel=False, show=False)
        show_fig(plt.gcf(), f"gene_violins_res{res}", "ge_vln")


with tab_gene:
    gene_tab()


st.sidebar.markdown("---")
st.sidebar.caption(f"Session {datetime.now():%Y-%m-%d %H:%M}")
