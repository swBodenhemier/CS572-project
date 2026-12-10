import argparse
import json
import os
from pathlib import Path

os.environ["NUMBA_CPU_NAME"] = "generic"

import pandas as pd
import torch
from sklearn.decomposition import PCA

from .encoder import train_encoder
from .evaluate import evaluate
from .helpers import (
    cluster_benchmark,
    cold_protocol,
    completion_queries,
    features,
    load_raw,
    split,
)


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rec, clusters, protocols = [], [], []

    for seed in args.seeds:
        tracks, playlists = load_raw(args.data_dir, args.max_playlists, seed)
        train, test = split(playlists, seed)
        normal = completion_queries(test, seed + 1)
        cold_train, cold, held = cold_protocol(train, test, seed + 2)

        if not cold:
            raise ValueError("No cold-start queries")

        protocols.append(
            {
                "seed": seed,
                "tracks": len(tracks),
                "train": len(train),
                "test": len(test),
                "held": len(held),
                "cold_queries": len(cold),
            }
        )

        for subset in args.feature_sets:
            x, cols = features(tracks, subset)
            model, emb = train_encoder(x, train, seed, args.epochs, 256, args.device)
            _, cold_emb = train_encoder(
                x, cold_train, seed + 7, args.epochs, 256, args.device
            )

            reps = {
                "raw": x,
                "pca": PCA(
                    n_components=min(10, x.shape[1], len(x) - 1), random_state=seed
                ).fit_transform(x),
                "learned": emb,
            }

            if not args.skip_umap:
                import umap

                reps["umap"] = umap.UMAP(
                    n_components=min(10, x.shape[1], len(x) - 2),
                    n_neighbors=min(15, len(x) - 1),
                    random_state=seed,
                ).fit_transform(x)

            for name, z in reps.items():
                rows, _ = cluster_benchmark(
                    z, seed, [args.clusters], args.cluster_samples
                )

                clusters.extend(
                    dict(seed=seed, feature_set=subset, representation=name, **r)
                    for r in rows
                )

                for protocol, q, t, candidates in [
                    ("standard", normal, train, None),
                    ("cold_start", cold, cold_train, held),
                ]:
                    z_eval = (
                        cold_emb
                        if protocol == "cold_start" and name == "learned"
                        else z
                    )

                    scores = evaluate(
                        z_eval, q, t, seed, args.clusters, candidate_filter=candidates
                    )

                    for method, models in scores.items():
                        for algorithm, values in models.items():
                            rec.append(
                                dict(
                                    seed=seed,
                                    feature_set=subset,
                                    representation=name,
                                    protocol=protocol,
                                    method=method,
                                    algorithm=algorithm,
                                    **values,
                                )
                            )

            torch.save(
                {"state_dict": model.state_dict(), "features": cols},
                args.output_dir / f"encoder_{subset}_{seed}.pt",
            )

    df = pd.DataFrame(rec)
    df.to_csv(args.output_dir / "recommendation_metrics.csv", index=False)
    pd.DataFrame(clusters).to_csv(
        args.output_dir / "clustering_metrics.csv", index=False
    )

    keys = ["feature_set", "representation", "protocol", "method", "algorithm"]
    metrics = ["hit_rate_at_10", "recall_at_10", "precision_at_10"]
    summary = df.groupby(keys)[metrics].agg(["mean", "std", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(
        args.output_dir / "recommendation_summary.csv", index=False
    )

    (args.output_dir / "protocol.json").write_text(
        json.dumps(
            {
                "runs": protocols,
                "transductive": True,
                "umap_enabled": not args.skip_umap,
                "epochs": args.epochs,
                "clusters": args.clusters,
            },
            indent=2,
        )
    )

    import matplotlib.pyplot as plt

    for (subset, protocol), group in df.groupby(["feature_set", "protocol"]):
        table = (
            group.groupby(["representation", "method", "algorithm"])
            .hit_rate_at_10.mean()
            .unstack(["method", "algorithm"])
        )

        ax = table.plot.bar(figsize=(12, 5))
        ax.set_ylabel("Mean Hit Rate@10")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(args.output_dir / f"{subset}_{protocol}.png", dpi=150)
        plt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument(
        "--feature-sets", nargs="+", choices=["audio", "all"], default=["audio", "all"]
    )
    p.add_argument("--max-playlists", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--clusters", type=int, default=15)
    p.add_argument("--cluster-samples", type=int, default=1200)
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip-umap", action="store_true")
    args = p.parse_args()

    if len(set(args.seeds)) != len(args.seeds) or args.epochs < 1 or args.clusters < 2:
        p.error("Use unique seeds, positive epochs and at least two clusters")
    run(args)


if __name__ == "__main__":
    main()
