from __future__ import annotations

import copy
from collections import defaultdict

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from cs572_project.experiment_v2 import collab_index

matplotlib.use("Agg")


def evaluate_v3(x, queries, train, seed, n_clusters=15, candidate_filter=None):
    k = 10
    weight = 0.5
    models = ("KNN", "KMeans", "GMM")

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

    x = np.asarray(x, dtype=np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    # Audio KNN
    nn = NearestNeighbors(n_neighbors=min(len(x), 200), metric="cosine").fit(x)

    # Audio cluster models
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(x)
    gmm = GaussianMixture(n_components=n_clusters, random_state=seed).fit(x)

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
                audio_knn[int(item)] += max(0.0, 1.0 - float(distance))

        # KMeans score: give candidates the share of seed songs in their cluster.
        seed_cluster_counts = defaultdict(int)
        for s in seeds:
            seed_cluster_counts[cluster_labels[s]] += 1

        audio_kmeans = {
            i: seed_cluster_counts[cluster_labels[i]] / len(seeds)
            for i in range(len(x))
            if i not in exclude
        }

        # GMM score: average posterior overlap with the observed songs.
        seed_probs = gmm_probs[seeds].mean(axis=0)
        audio_gmm = {
            i: float(np.dot(gmm_probs[i], seed_probs))
            for i in range(len(x))
            if i not in exclude
        }

        # Existing collaborative scoring remains the KNN-style baseline.
        collab_scores = defaultdict(float)
        for s in seeds:
            for item, value in collab.get(s, {}).items():
                collab_scores[item] += value

        audio_scores = {
            "KNN": norm(audio_knn, exclude),
            "KMeans": norm(audio_kmeans, exclude),
            "GMM": norm(audio_gmm, exclude),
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


def plot_results_v3(out, folder):
    out = copy.deepcopy(out)
    for rec in out["experiments"].values():
        rec["loss"] = [float("nan")]

    folder.mkdir(parents=True, exist_ok=True)

    def save(name):
        plt.tight_layout()
        plt.savefig(folder / name, dpi=180, bbox_inches="tight")
        plt.close()

    for subset, record in out["experiments"].items():
        loss = record["loss"]
        plt.figure(figsize=(7, 4))
        plt.plot(range(1, len(loss) + 1), loss, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Contrastive loss")
        plt.title(f"{subset}: training loss")
        save(f"{subset}_loss.png")

        fig, ax = plt.subplots(figsize=(8, 4))
        names = ["audio", "collaborative", "hybrid"]
        rep = ["raw", "pca", "learned"]
        width = 0.25
        for i, r in enumerate(rep):
            vals = [record["standard"][r][m]["hit_rate_at_10"] * 100 for m in names]
            ax.bar(np.arange(3) + (i - 1) * width, vals, width, label=r)
        ax.set_xticks(range(3), names)
        ax.set_ylabel("Hit Rate@10 (%)")
        ax.set_title(f"{subset}: test playlist completion")
        ax.legend()
        save(f"{subset}_hit_rate.png")

        fig, ax = plt.subplots(figsize=(7, 4))
        for r in ["raw", "learned"]:
            v = record["cold_start"][r]["audio"]["hit_rate_at_10"]
            ax.bar(r, 100 * v if v is not None else 0)
        ax.set_ylabel("Hit Rate@10 (%)")
        ax.set_title(f"{subset}: cold-start, held-out candidates only")
        save(f"{subset}_cold_start.png")

    for rec in out["experiments"].values():
        rec["loss"] = []
    for f in folder.glob("*_loss.png"):
        f.unlink()
