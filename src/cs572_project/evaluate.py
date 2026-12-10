from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from cs572_project.helpers import collab_index


def evaluate(x, queries, train, seed, n_clusters=15, candidate_filter=None):
    k = 10
    weight = 0.5
    models = ("KNN", "KMeans", "GMM", "HDBScan")

    def norm(scores, exclude):
        scores = {
            i: value
            for i, value in scores.items()
            if i not in exclude
            and (candidate_filter is None or i in candidate_filter)
            and value > 0
        }
        max_value = max(scores.values(), default=0)
        return (
            {i: value / max_value for i, value in scores.items()} if max_value else {}
        )

    def metrics(ranking, hidden):
        hits = len(set(ranking) & set(hidden))
        return (float(hits > 0), hits / len(hidden), hits / k)

    x = np.array(x, dtype=np.float32, copy=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    n_clusters = min(n_clusters, len(x) - 1)
    if n_clusters < 2:
        raise ValueError("At least three tracks required")
    # Audio KNN
    candidate_ids = np.array(
        sorted(candidate_filter) if candidate_filter is not None else range(len(x)),
        dtype=int,
    )
    if not len(candidate_ids):
        raise ValueError("Empty candidate catalog")
    nn = NearestNeighbors(
        n_neighbors=min(len(candidate_ids), 200), metric="cosine"
    ).fit(x[candidate_ids])

    # Audio cluster models
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(x)
    gmm = GaussianMixture(n_components=n_clusters, random_state=seed).fit(x)
    hdb = HDBSCAN(
        min_cluster_size=n_clusters,
        min_samples=None,
        metric="euclidean",
    ).fit(x)

    hdb_labels = hdb.labels_
    hdb_probs = hdb.probabilities_

    cluster_labels = km.labels_
    gmm_probs = gmm.predict_proba(x)

    collab = collab_index(train)

    scores = {
        "audio": {model: [] for model in models},
        "collaborative": {"KNN": []},
        "hybrid": {model: [] for model in models},
    }

    for observed, hidden in queries:
        if not observed or not hidden:
            continue

        seeds = observed[:30]
        exclude = set(observed)

        # Audio KNN scores
        distances, neighbors = nn.kneighbors(x[seeds])
        audio_knn = defaultdict(float)
        for row, row_distances in zip(neighbors, distances):
            for item, distance in zip(row, row_distances):
                audio_knn[int(candidate_ids[item])] += max(0.0, 1.0 - float(distance))

        # KMeans score
        seed_cluster_counts = defaultdict(int)
        for s in seeds:
            seed_cluster_counts[cluster_labels[s]] += 1

        audio_kmeans = {
            i: seed_cluster_counts[cluster_labels[i]] / len(seeds)
            for i in range(len(x))
            if i not in exclude
        }

        # GMM score
        seed_probs = gmm_probs[seeds].mean(axis=0)
        audio_gmm = {
            i: float(np.dot(gmm_probs[i], seed_probs))
            for i in range(len(x))
            if i not in exclude
        }

        seed_cluster_support = defaultdict(float)

        # HDBScan score
        for s in seeds:
            label = hdb_labels[s]
            if label != -1:
                seed_cluster_support[label] += float(hdb_probs[s])

        total_support = sum(seed_cluster_support.values())

        audio_hdbscan = {}
        if total_support > 0:
            for i, label in enumerate(hdb_labels):
                if i not in exclude and label != -1 and seed_cluster_support[label] > 0:
                    audio_hdbscan[i] = (
                        float(hdb_probs[i])
                        * seed_cluster_support[label]
                        / total_support
                    )

        # Existing collaborative scoring remains the KNN-style baseline.
        collab_scores = defaultdict(float)
        for s in seeds:
            for item, value in collab.get(s, {}).items():
                collab_scores[item] += value

        audio_scores = {
            "KNN": norm(audio_knn, exclude),
            "KMeans": norm(audio_kmeans, exclude),
            "GMM": norm(audio_gmm, exclude),
            "HDBScan": norm(audio_hdbscan, exclude),
        }
        collab_scores = norm(collab_scores, exclude)

        rankings = {
            "audio": {
                model: sorted(scores_, key=lambda i: (-scores_[i], i))[:k]
                for model, scores_ in audio_scores.items()
            },
            "collaborative": {
                "KNN": sorted(collab_scores, key=lambda i: (-collab_scores[i], i))[:k]
            },
            "hybrid": {},
        }

        for model, audio_scores_ in audio_scores.items():
            hybrid_scores = {
                i: weight * audio_scores_.get(i, 0)
                + (1 - weight) * collab_scores.get(i, 0)
                for i in audio_scores_.keys() | collab_scores.keys()
            }
            rankings["hybrid"][model] = sorted(
                hybrid_scores, key=lambda i: (-hybrid_scores[i], i)
            )[:k]

        for category, methods in rankings.items():
            for model, ranking in methods.items():
                scores[category][model].append(metrics(ranking, hidden))

    out = {}
    for category, methods in scores.items():
        out[category] = {}
        for model, rows in methods.items():
            arr = np.asarray(rows, dtype=float).reshape(-1, 3)
            out[category][model] = {
                "hit_rate_at_10": float(arr[:, 0].mean()) if len(arr) else None,
                "recall_at_10": float(arr[:, 1].mean()) if len(arr) else None,
                "precision_at_10": float(arr[:, 2].mean()) if len(arr) else None,
                "n_test_playlists": len(rows),
            }

    return out
