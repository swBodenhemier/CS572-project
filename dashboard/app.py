import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from engine import recommend, representation_matrix
from extra_credit_hybrid import AdaptiveHybrid

from cs572_project.helpers import cold_protocol, collab_index, features, load_raw, split

st.set_page_config(page_title="Music Discovery Lab", page_icon="🎵", layout="wide")
st.title("Spotify Music Discovery Lab")
st.caption("CS572 | Interactive recommendation and unsupervised learning explorer")
RESULTS = ROOT / "results_final"


@st.cache_data
def load_results():
    return (
        pd.read_csv(RESULTS / "recommendation_summary.csv"),
        pd.read_csv(RESULTS / "clustering_metrics.csv"),
        json.loads((RESULTS / "protocol.json").read_text()),
    )


@st.cache_data(show_spinner="Preparing track catalog and playlist index...")
def catalog(seed, subset, representation, cold):
    tracks, playlists = load_raw(ROOT / "data", 3000, seed)
    train, test = split(playlists, seed)
    cold_train, _, held = cold_protocol(train, test, seed + 2)
    x, cols = features(tracks, subset)
    z = representation_matrix(x, cols, representation, RESULTS, subset, seed, cold)
    return tracks, x, cols, z, collab_index(train), collab_index(cold_train), held


performance, discover, explore = st.tabs(
    ["Benchmark results", "Discover music", "Explore clusters"]
)
with performance:
    try:
        summary, clusters, protocol = load_results()
    except (OSError, ValueError) as e:
        st.warning(f"Benchmark files unavailable: {e}")
    else:
        a, b, c = st.columns(3)
        a.metric("Random seeds", len(protocol["runs"]))
        b.metric("Recommendation configurations", len(summary))
        c.metric("Clustering records", len(clusters))
        st.caption(
            "Saved benchmark results; separate from live interactive settings. Cold-start protocol is transductive."
        )
        p = st.selectbox("Evaluation protocol", sorted(summary.protocol.unique()))
        f = st.selectbox(
            "Feature set", sorted(summary.feature_set.unique()), key="bench_features"
        )
        metric = st.selectbox(
            "Metric", ["hit_rate_at_10", "recall_at_10", "precision_at_10"]
        )
        m = metric + "_mean"
        view = summary[(summary.protocol == p) & (summary.feature_set == f)].copy()
        view["configuration"] = view.representation + " / " + view.algorithm
        st.plotly_chart(
            px.bar(
                view,
                x="configuration",
                y=m,
                color="method",
                barmode="group",
                error_y=metric + "_std",
                labels={m: metric.replace("_", " ")},
            ),
            use_container_width=True,
        )
        st.dataframe(
            view.sort_values(m, ascending=False),
            hide_index=True,
            use_container_width=True,
        )
        st.subheader("Clustering benchmark")
        st.caption(
            "Silhouette excludes HDBSCAN noise; inspect noise fraction alongside score."
        )
        st.plotly_chart(
            px.scatter(
                clusters,
                x="noise_fraction",
                y="silhouette",
                color="method",
                symbol="representation",
                hover_data=["seed", "feature_set", "clusters", "min_cluster_size"],
            ),
            use_container_width=True,
        )
        st.dataframe(clusters, hide_index=True, use_container_width=True)
        st.download_button(
            "Download benchmark summary",
            summary.to_csv(index=False),
            "recommendation_summary.csv",
            "text/csv",
        )

with st.sidebar:
    st.header("Live discovery settings")
    seed = st.selectbox("Random seed", [42, 43, 44])
    subset = st.selectbox("Features", ["audio", "all"])
    cold = st.toggle("Cold-start candidate catalog")
    representation = st.selectbox(
        "Representation",
        ["Raw", "PCA", "UMAP"] if cold else ["Learned", "Raw", "PCA", "UMAP"],
    )
    method = st.selectbox(
        "Recommendation method", ["adaptive hybrid", "hybrid", "audio", "collaborative"]
    )
    weight = st.slider("Audio weight (hybrid only)", 0.0, 1.0, 0.5, 0.05)
    k = st.slider("Number of recommendations", 5, 30, 10)
    st.caption(
        "Live KNN-style ranking uses training playlist co-occurrence and feature or learned embedding similarity. No model retraining. Cold-start encoder checkpoints were not saved."
    )
try:
    tracks, x, cols, z, normal_index, cold_index, held = catalog(
        seed, subset, representation, cold
    )
except (OSError, ValueError) as e:
    with discover:
        st.warning(
            f"Local dataset required: {e}. Run the existing setup notebook first."
        )
    with explore:
        st.info("Cluster exploration requires the local dataset.")
    st.stop()
name = tracks.get("track_name", tracks.track_uri).fillna("Unknown").astype(str)
artist = tracks.get("artists", pd.Series("", index=tracks.index)).fillna("").astype(str)
labels = {
    i: f"{name.iloc[i]} — {artist.iloc[i]} [{tracks.track_uri.iloc[i]}]"
    for i in range(len(tracks))
}
with discover:
    st.subheader("Build a seed playlist")
    selected = st.multiselect(
        "Search songs or artists",
        list(labels),
        format_func=labels.get,
        max_selections=30,
    )
    st.caption(
        f"{len(held) if cold else len(tracks):,} candidate tracks | "
        + (
            "Simulated cold-start: held-out tracks only; no held-out playlist interactions."
            if cold
            else "Standard catalog"
        )
    )
    if selected:
        if method == "adaptive hybrid":
            rows, actual_weight = AdaptiveHybrid(
                z, cold_index if cold else normal_index
            ).recommend(selected, held if cold else None, k)
            st.caption(f"Adaptive feature weight: {actual_weight:.2f} | Extra credit")
        else:
            rows = recommend(
                z,
                cold_index if cold else normal_index,
                selected,
                held if cold else None,
                method,
                weight,
                k,
            )
        if not rows:
            st.info(
                "No positive-score candidates. Collaborative filtering cannot score held-out tracks; try audio or hybrid."
            )
        else:
            result = pd.DataFrame(
                [
                    {
                        "track": name.iloc[i],
                        "artist": artist.iloc[i],
                        "score": s,
                        "feature_score": a,
                        "collaborative_score": c,
                        "track_uri": tracks.track_uri.iloc[i],
                    }
                    for i, s, a, c in rows
                ]
            )
            st.dataframe(result, hide_index=True, use_container_width=True)
            st.download_button(
                "Export recommendations",
                result.to_csv(index=False),
                "recommended_tracks.csv",
                "text/csv",
            )
            chosen = st.selectbox(
                "Explain a recommendation",
                [i for i, *_ in rows],
                format_func=labels.get,
            )
            _, score, a, c = next(r for r in rows if r[0] == chosen)
            st.write(
                f"Ranking score: {score:.3f} | Feature component: {a:.3f} | Collaborative component: {c:.3f}"
            )
            dif = np.abs(x[chosen] - x[selected].mean(axis=0))
            comparison = pd.DataFrame(
                {"feature": cols, "absolute standardized difference": dif}
            ).sort_values("absolute standardized difference")
            st.plotly_chart(
                px.bar(
                    comparison,
                    x="absolute standardized difference",
                    y="feature",
                    orientation="h",
                ),
                use_container_width=True,
            )
            st.caption(
                "Smaller differences indicate closer feature values to the seed playlist centroid; descriptive, not causal attribution."
            )
    else:
        st.info("Select at least one seed song to generate recommendations.")


@st.cache_data
def cluster_map(z, seed, algorithm, n):
    if algorithm == "HDBSCAN":
        from sklearn.cluster import HDBSCAN

        lab = HDBSCAN(min_cluster_size=n).fit_predict(z)
    else:
        lab = KMeans(
            n_clusters=min(n, len(z) - 1), random_state=seed, n_init=10
        ).fit_predict(z)
    xy = PCA(n_components=2).fit_transform(z)
    return xy, lab


with explore:
    st.subheader("Interactive cluster map")
    algorithm = st.selectbox("Clustering algorithm", ["KMeans", "HDBSCAN"])
    n = st.slider("Clusters / minimum cluster size", 5, 30, 15)
    xy, lab = cluster_map(z, seed, algorithm, n)
    plot = pd.DataFrame(
        {
            "PC1": xy[:, 0],
            "PC2": xy[:, 1],
            "cluster": np.where(lab == -1, "Noise", lab.astype(str)),
            "track": name,
            "artist": artist,
        }
    )
    st.plotly_chart(
        px.scatter(
            plot, x="PC1", y="PC2", color="cluster", hover_data=["track", "artist"]
        ),
        use_container_width=True,
    )
    st.caption(
        "Two-dimensional PCA projection of live clustering, not the saved benchmark clustering. Cluster labels are arbitrary."
    )
    st.dataframe(
        plot.groupby("cluster").size().rename("tracks").reset_index(), hide_index=True
    )
