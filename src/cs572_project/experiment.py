"""Leakage-aware Spotify contrastive learning and recommendation experiment.

Run from repository root: uv run python -m cs572_project.experiment
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from .encoder import MLPEncoder

EXCLUDE = {"track_uri", "artists", "album_name", "track_name", "track_genre"}


def load_data(data_dir: Path, seed: int, max_playlists: int):
    tracks = pd.read_csv(data_dir / "tracks.csv").drop_duplicates("track_uri")
    associations = pd.read_csv(data_dir / "playlist_tracks.csv")
    if "pid" not in associations.columns:
        raise ValueError("playlist_tracks.csv lacks pid; rerun updated setup notebook to retain playlist membership")
    associations = associations[["pid", "track_uri"]].dropna().drop_duplicates()
    associations["track_uri"] = associations["track_uri"].astype(str).str.removeprefix("spotify:track:")
    tracks["track_uri"] = tracks["track_uri"].astype(str).str.removeprefix("spotify:track:")
    associations = associations[associations.track_uri.isin(set(tracks.track_uri))]
    counts = associations.groupby("pid").track_uri.nunique()
    valid = counts[counts >= 5].index.to_numpy()
    rng = np.random.default_rng(seed)
    if len(valid) > max_playlists:
        valid = rng.choice(valid, max_playlists, replace=False)
    associations = associations[associations.pid.isin(valid)].copy()
    tracks = tracks[tracks.track_uri.isin(set(associations.track_uri))].reset_index(drop=True)
    cols = [c for c in tracks if c not in EXCLUDE and (pd.api.types.is_numeric_dtype(tracks[c]) or c == "explicit")]
    values = tracks[cols].copy()
    if "explicit" in values:
        values["explicit"] = values["explicit"].astype(str).str.lower().isin(["true", "1"]).astype(float)
    values = values.apply(pd.to_numeric, errors="coerce")
    values = values.fillna(values.median()).fillna(0)
    x = StandardScaler().fit_transform(values).astype("float32")
    idx = dict(zip(tracks.track_uri, range(len(tracks))))
    playlists = [list(dict.fromkeys(idx[t] for t in group.track_uri if t in idx))
                 for _, group in associations.groupby("pid")]
    return tracks, x, [p for p in playlists if len(p) >= 5], cols


def split_playlists(playlists, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(playlists))
    cut = int(0.8 * len(order))
    train = [playlists[i] for i in order[:cut]]
    test = [playlists[i] for i in order[cut:]]
    # Withhold 20% of songs in each test playlist for recommendation evaluation.
    queries = []
    for p in test:
        shuffled = rng.permutation(p).tolist()
        n_hidden = max(1, int(len(p) * 0.2))
        queries.append((shuffled[n_hidden:], set(shuffled[:n_hidden])))
    return train, queries


def make_pairs(playlists, rng, pairs_per_playlist=12):
    pairs = []
    for p in playlists:
        if len(p) < 2:
            continue
        a = rng.choice(p, size=pairs_per_playlist)
        b = rng.choice(p, size=pairs_per_playlist)
        pairs.extend((int(i), int(j)) for i, j in zip(a, b) if i != j)
    if not pairs:
        raise ValueError("No training pairs found")
    return np.asarray(pairs, dtype=np.int64)


def train_encoder(x, playlists, seed, epochs, batch_size, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MLPEncoder(x.shape[1], 32, hidden_dims=(128, 64), dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    features = torch.from_numpy(x).to(device)
    for epoch in range(epochs):
        pairs = make_pairs(playlists, rng)
        rng.shuffle(pairs)
        model.train()
        losses = []
        for batch in np.array_split(pairs, max(1, int(np.ceil(len(pairs) / batch_size)))):
            if len(batch) < 2:
                continue
            left = F.normalize(model(features[batch[:, 0]]), dim=1)
            right = F.normalize(model(features[batch[:, 1]]), dim=1)
            # In-batch negatives; some may be false negatives due to overlapping playlists.
            logits = left @ right.T / 0.15
            labels = torch.arange(len(batch), device=device)
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}/{epochs} contrastive_loss={np.mean(losses):.4f}")
    model.eval()
    with torch.no_grad():
        embedding = np.concatenate([model(features[i:i + 4096]).cpu().numpy()
                                    for i in range(0, len(x), 4096)])
    return model.cpu(), embedding


def collaborative_neighbors(train, n_tracks, k=30):
    # Co-occurrence counts are computed from training playlists ONLY.
    from collections import Counter, defaultdict
    counts = Counter()
    co = defaultdict(Counter)
    for p in train:
        unique = list(set(p))
        counts.update(unique)
        for i in unique:
            co[i].update(j for j in unique if i != j)
    result = {}
    for i, counter in co.items():
        result[i] = {j: value / np.sqrt(counts[i] * counts[j])
                     for j, value in counter.most_common(k * 4)}
    return result


def evaluate(embeddings, queries, train, k=10, hybrid_weight=0.5):
    normalized = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
    knn = NearestNeighbors(n_neighbors=min(len(embeddings), 200), metric="cosine").fit(normalized)
    collaborative = collaborative_neighbors(train, len(embeddings))
    results = {"audio": [], "collaborative": [], "hybrid": []}
    for observed, hidden in queries:
        if not observed or not hidden:
            continue
        # Score using up to 30 seed songs, but exclude ALL observed songs from recommendations.
        seeds = observed[:30]
        _, neighbors = knn.kneighbors(normalized[seeds])
        audio = {}
        for seed, nbrs in zip(seeds, neighbors):
            for j in nbrs:
                j = int(j)
                audio[j] = audio.get(j, 0) + float(normalized[seed] @ normalized[j])
        collab = {}
        for seed in seeds:
            for j, score in collaborative.get(seed, {}).items():
                collab[j] = collab.get(j, 0) + score
        excluded = set(observed)
        def normalized_scores(scores):
            scores = {j: max(0.0, s) for j, s in scores.items() if j not in excluded}
            high = max(scores.values(), default=0)
            return {j: s / high for j, s in scores.items()} if high else {}
        a, c = normalized_scores(audio), normalized_scores(collab)
        h = {j: hybrid_weight * a.get(j, 0) + (1 - hybrid_weight) * c.get(j, 0)
             for j in a.keys() | c.keys()}
        for name, scores in (("audio", a), ("collaborative", c), ("hybrid", h)):
            ranked = sorted(scores, key=scores.get, reverse=True)[:k]
            results[name].append((float(bool(set(ranked) & hidden)), len(set(ranked) & hidden) / len(hidden)))
    return {name: {"hit_rate_at_10": float(np.mean([v[0] for v in vals])) if vals else 0.0,
                   "recall_at_10": float(np.mean([v[1] for v in vals])) if vals else 0.0,
                   "n_test_playlists": len(vals)} for name, vals in results.items()}


def clustering_metrics(x, seed, max_samples=1200):
    """Compare promised clustering algorithms on the same reproducible sample."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(x), min(len(x), max_samples), replace=False)
    sample = x[indices]
    metrics = []
    for k in (5, 10, 20):
        if k >= len(sample):
            continue
        methods = {
            "kmeans": lambda: KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(sample),
            "gmm": lambda: GaussianMixture(n_components=k, covariance_type="diag", random_state=seed, reg_covar=1e-4).fit_predict(sample),
            "spectral": lambda: SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=min(10, len(sample)-1), random_state=seed, assign_labels="kmeans").fit_predict(sample),
        }
        for method, predict in methods.items():
            try:
                labels = predict()
                if len(set(labels)) < 2 or len(set(labels)) >= len(sample):
                    continue
                metrics.append({"method": method, "clusters": k,
                                "silhouette": float(silhouette_score(sample, labels)),
                                "davies_bouldin": float(davies_bouldin_score(sample, labels))})
            except ValueError as exc:
                print(f"Skipping {method} k={k}: {exc}")
    return metrics


def cold_start_queries(playlists, train, seed, holdout_fraction=0.1):
    """Evaluate on songs absent from *all* training playlists.

    Returns filtered training playlists and playlist-completion queries with
    held-out tracks as targets.  The encoder still receives their audio features
    at inference, which is the content-based cold-start setting.
    """
    rng = np.random.default_rng(seed)
    training_tracks = sorted(set(t for playlist in train for t in playlist))
    n_holdout = max(1, round(len(training_tracks) * holdout_fraction))
    heldout = set(rng.choice(training_tracks, size=n_holdout, replace=False).tolist())
    clean_train = [[t for t in playlist if t not in heldout] for playlist in train]
    clean_train = [p for p in clean_train if len(p) >= 2]
    queries = []
    for playlist in playlists:
        hidden = set(playlist) & heldout
        observed = [t for t in playlist if t not in heldout]
        if hidden and observed:
            queries.append((observed, hidden))
    return clean_train, queries, len(heldout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-playlists", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cluster-samples", type=int, default=1200)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tracks, x, playlists, cols = load_data(args.data_dir, args.seed, args.max_playlists)
    train, queries = split_playlists(playlists, args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cold_train, cold_queries, heldout_count = cold_start_queries(playlists, train, args.seed)
    model, embeddings = train_encoder(x, cold_train, args.seed, args.epochs, args.batch_size, device)
    pca = PCA(n_components=min(10, x.shape[1], len(x)), random_state=args.seed)
    pca_x = pca.fit_transform(x).astype("float32")
    metrics = {"raw_features": evaluate(x, queries, cold_train),
               "pca_features": evaluate(pca_x, queries, cold_train),
               "learned_embeddings": evaluate(embeddings, queries, cold_train),
               "cold_start": {"heldout_training_songs": heldout_count,
                              "raw_features": evaluate(x, cold_queries, cold_train),
                              "learned_embeddings": evaluate(embeddings, cold_queries, cold_train)},
               "cluster_comparison": {"raw": clustering_metrics(x, args.seed, args.cluster_samples),
                                      "pca": clustering_metrics(pca_x, args.seed, args.cluster_samples),
                                      "learned": clustering_metrics(embeddings, args.seed, args.cluster_samples)},
               "dataset": {"tracks": len(tracks), "train_playlists": len(train),
                           "test_playlists": len(queries), "features": cols}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "features": cols}, args.output_dir / "encoder.pt")
    np.save(args.output_dir / "embeddings.npy", embeddings)
    tracks[["track_uri", "track_name", "artists"]].to_csv(args.output_dir / "track_index.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
