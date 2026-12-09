from __future__ import annotations

import time
import warnings
from collections import Counter, defaultdict

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

AUDIO = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
]
EXCLUDED = {
    "track_uri",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "Unnamed: 0",
}


def load_raw(folder, max_playlists, seed):
    tracks = pd.read_csv(folder / "tracks.csv", low_memory=False)
    assoc = pd.read_csv(folder / "playlist_tracks.csv", usecols=["pid", "track_uri"])
    if "track_uri" not in tracks:
        raise ValueError("tracks.csv must contain track_uri")
    for df in (tracks, assoc):
        df["track_uri"] = (
            df["track_uri"]
            .astype("string")
            .str.replace("spotify:track:", "", regex=False)
            .str.strip()
        )
    tracks = tracks.dropna(subset=["track_uri"]).drop_duplicates("track_uri").copy()
    assoc = assoc.dropna().drop_duplicates()
    assoc = assoc[assoc.track_uri.isin(set(tracks.track_uri))]
    counts = assoc.groupby("pid").track_uri.nunique()
    ids = counts[counts >= 5].index.to_numpy()
    if len(ids) < 10:
        raise ValueError(
            "Fewer than 10 playlists with >=5 matched songs; inspect setup output"
        )
    rng = np.random.default_rng(seed)
    if max_playlists and len(ids) > max_playlists:
        ids = rng.choice(ids, max_playlists, replace=False)
    assoc = assoc[assoc.pid.isin(ids)]
    tracks = tracks[tracks.track_uri.isin(set(assoc.track_uri))].reset_index(drop=True)
    lookup = {uri: i for i, uri in enumerate(tracks.track_uri)}
    playlists = [
        list(dict.fromkeys(lookup[t] for t in g.track_uri))
        for _, g in assoc.groupby("pid")
    ]
    return tracks, playlists


def features(tracks, subset):
    cols = [
        c
        for c in tracks
        if c not in EXCLUDED
        and (pd.api.types.is_numeric_dtype(tracks[c]) or c == "explicit")
    ]
    if subset == "audio":
        cols = [c for c in AUDIO if c in cols]
    if len(cols) < 3:
        raise ValueError(f"Only {len(cols)} usable features in {subset}")
    x = tracks[cols].copy()
    if "explicit" in x:
        x["explicit"] = (
            x["explicit"].astype(str).str.lower().isin(["true", "1"]).astype(float)
        )
    x = x.apply(pd.to_numeric, errors="coerce")
    # Unsupervised transductive feature scaling: no playlist membership or labels used.
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.fillna(x.median()).fillna(0)
    x = StandardScaler().fit_transform(x).astype("float32")
    return x, cols


def split(playlists, seed):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(playlists))
    cut = int(0.8 * len(ids))
    return [playlists[i] for i in ids[:cut]], [playlists[i] for i in ids[cut:]]


def completion_queries(test, seed, fraction=0.2):
    rng = np.random.default_rng(seed)
    q = []
    for p in test:
        shuffled = rng.permutation(p).tolist()
        n = max(1, int(round(len(p) * fraction)))
        q.append((shuffled[n:], set(shuffled[:n])))
    return [(a, b) for a, b in q if a and b]


def cold_protocol(train, test, seed, fraction=0.2):
    """Hold out 20% of unique training-song IDs, remove from all train playlists.
    Evaluate ONLY test playlists that contain held-out IDs; never train on held-out IDs.
    """
    rng = np.random.default_rng(seed)
    unique = np.array(sorted({t for p in train for t in p}), dtype=int)
    if len(unique) < 10:
        raise ValueError("Insufficient training songs")
    held = set(
        rng.choice(
            unique, size=max(1, int(round(len(unique) * fraction))), replace=False
        ).tolist()
    )
    filtered = [[t for t in p if t not in held] for p in train]
    filtered = [p for p in filtered if len(p) >= 2]
    queries = [([t for t in p if t not in held], set(p) & held) for p in test]
    queries = [(a, b) for a, b in queries if a and b]
    assert not any(t in held for p in filtered for t in p)
    return filtered, queries, held


def collab_index(train):
    counts = Counter()
    co = defaultdict(Counter)
    for p in train:
        u = set(p)
        counts.update(u)
        for i in u:
            co[i].update(u - {i})
    return {
        i: {j: v / np.sqrt(counts[i] * counts[j]) for j, v in js.items()}
        for i, js in co.items()
    }


def cluster_benchmark(x, seed, ks, sample_size, do_hdbscan=True):
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(x), min(len(x), sample_size), replace=False)
    z = x[ix]
    records = []
    labels_best = None
    best = -np.inf
    for k in ks:
        if k >= len(z):
            continue
        models = {
            "kmeans": lambda: KMeans(
                n_clusters=k, n_init=10, random_state=seed
            ).fit_predict(z),
            "gmm": lambda: GaussianMixture(
                n_components=k,
                covariance_type="diag",
                reg_covar=1e-4,
                random_state=seed,
            ).fit_predict(z),
        }
        for name, fn in models.items():
            start = time.perf_counter()
            try:
                labels = fn()
                row = cluster_scores(z, labels)
                if row:
                    row.update(
                        method=name,
                        k=k,
                        runtime_seconds=round(time.perf_counter() - start, 3),
                    )
                    records.append(row)
                    if name == "kmeans" and row["silhouette"] > best:
                        best = row["silhouette"]
                        labels_best = (ix, labels, k)
            except Exception as exc:
                warnings.warn(f"{name} k={k} failed: {exc}")
    if do_hdbscan:
        try:
            from sklearn.cluster import HDBSCAN

            for m in (5, 10, 20):
                start = time.perf_counter()
                labels = HDBSCAN(min_cluster_size=m).fit_predict(z)
                row = cluster_scores(z, labels)
                if row:
                    row.update(
                        method="hdbscan",
                        k=None,
                        min_cluster_size=m,
                        runtime_seconds=round(time.perf_counter() - start, 3),
                    )
                    records.append(row)
        except ImportError:
            warnings.warn("HDBSCAN unavailable; update scikit-learn")
    return records, labels_best


def cluster_scores(x, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    ncl = len(set(labels[mask]))
    noise = int((~mask).sum())
    if ncl < 2 or mask.sum() <= ncl:
        return None
    # HDBSCAN scores on assigned (non-noise) points only; noise fraction always reported.
    return {
        "clusters": ncl,
        "silhouette": float(
            silhouette_score(
                x[mask],
                labels[mask],
                sample_size=min(1000, mask.sum()),
                random_state=42,
            )
        ),
        "davies_bouldin": float(davies_bouldin_score(x[mask], labels[mask])),
        "calinski_harabasz": float(calinski_harabasz_score(x[mask], labels[mask])),
        "noise_fraction": noise / len(labels),
        "assigned_tracks": int(mask.sum()),
    }
