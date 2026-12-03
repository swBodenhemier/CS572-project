# CS572-project

## Info

### Datasets

* [spotify_million](https://www.kaggle.com/datasets/himanshuwagh/spotify-million)
* [spotify_tracks](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

### Other important links

* [Base paper](https://ace.ewapub.com/article/view/13795)

## Setup

If you haven't already, [install uv](https://docs.astral.sh/uv/getting-started/installation/#pypi)

Run `uv sync` to create the virtual environment, in VSCode open the jupyter notebook and select the local .venv kernel.

### Install the datasets

Run all in the setup.ipynb file to create the playlist.csv, playlist_tracks.csv, and tracks.csv files in the data folder.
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
