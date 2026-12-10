# Do Clusters Make Good Recommendations?

## About

Streaming platforms boast vast catalogs of tracks, implying that recommenders need to connect tracks to listener preferences. One way to achieve this is to group tracks into clusters based on numerical inputs (e.g. Danceability, energy, acousticness, tempo, valence) under the assumption that tracks within a cluster share relationships and, hence, would appeal to the same list curator. This last assumption might not necessarily be true – playlists are, at times, curatorial constructions wherein relationships may be contextually and/or culturally oriented (i.e., sharing similar acoustic characteristics is not a prerequisite for playlist inclusion). Consequently, traditional clustering evaluation metrics (cohesion and separation) do not, directly, assess recommendation utility (song relevance).

Research Question: Can well-clustered music be leveraged for effective recommendation without supervision? We examine a handful of raw, PCA, UMAP and learned embeddings, in conjunction with K-Means, GMM and HDBSCAN clustering, against content-based, collaborative filtering, and hybrid recommenders, with playlist completion as the proxy of song-song relationships. The item cold-start, wherein new songs exist with content-based features but without playlist histories, is studied as well. Our aims are to (1) examine K-Means, GMM, and HDBSCAN clustering; (2) assess the impact of PCA, UMAP, and contrastive learning on clusters; (3) verify if superior clustering metrics guarantee improved recommendation performance; (4) contrast content-based, collaborative, and hybrid recommendation techniques; (5) measure recommender robustness under standard and cold-start settings.

## Setup

If you haven't already, [install uv](https://docs.astral.sh/uv/getting-started/installation/#pypi)

Run `uv sync` to create the virtual environment.

To use jupyter notebooks, open them in VSCode (with the Jupyter extension added) and select the Python kernal that is housed in this projects .venv folder.

### Install the datasets

From the repository root, run the command `uv run setup` (this may take several minutes)

## Run the project

From the repository root, run the command `uv run main` (this will take several minutes)

There are several configuration options that you can optionally set:
| option | multiple | type | default |
| :--- | :---: | :---: | ---: |
| --data-dir | no | Path | data |
| --output-dir | no | Path | results |
| --seeds | yes | int | 42 43 44 |
| --feature-sets | yes | "audio" or "all" | audio all |
| --max-playlists | no | int | 3000 |
| --epochs | no | int | 10 |
| --clusters | no | int | 15 |
| --cluster-samples | no | int | 1200 |
| --device | no | "cpu" or "cuda" | cpu
| --skip-umap | no | flag | false |

## Final reproducible benchmark

From the repository root, after running the original setup notebook:

```sh
uv sync
uv run python -m unittest discover -s tests -v
uv run python -m cs572_project.final_experiment --seeds 42 43 44
```

Outputs go to `results_final/`: per-seed recommendation and clustering metrics,
mean/sample-standard-deviation/count recommendation summaries, protocol metadata,
encoder checkpoints and comparison figures. Use `--skip-umap` for a reduced
benchmark only, or `--device cuda` for GPU execution. The default is CPU.
The original V2/V3 results are historical and have not been regenerated.
The final runner uses the scikit-learn HDBSCAN implementation (rather than the
external hdbscan implementation used for the historical V3 results); numerical
results may differ. Cold-start candidate filtering now occurs before KNN search.
Scaling, PCA, UMAP and clustering are transductive: catalog features are visible,
but held-out playlist interactions are not used for encoder or collaborative training.
The current encoder produces 32-dimensional embeddings.

Validation in the supplied environment: seven unit tests passed; a two-seed,
one-epoch synthetic-data smoke run passed with UMAP disabled. Real Spotify CSVs
were absent from the supplied archive and UMAP was not installed locally, so the
full dataset and UMAP runs remain to be executed. No synthetic metrics are included
as Spotify results. Existing uv lock and dependency configuration are retained.

## View results

The final_results.ipynb jupyter notebook displays several different results from the project beyond what the paper and presentation discuss. Additionally, the results folder stores the entire project output for further perusal.