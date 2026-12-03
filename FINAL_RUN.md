# Final project
Extract into your existing CS572-project directory (merge folders, replace files). Keep your existing data and .venv. The archive includes the original experiment code, actual saved results and six checkpoints. Only final_results.ipynb is needed for presentation; original setup notebooks remain in your existing project.

Open final_results.ipynb in VS Code, choose cs572-project kernel, Run All. The saved graphs work without raw data; live recommendations and extra-credit evaluation need data/tracks.csv and data/playlist_tracks.csv from your existing setup. No retraining.

Optional dashboard: from the project directory run `uv run --with streamlit --with plotly streamlit run dashboard/app.py`.

Extra credit: dashboard/extra_credit_hybrid.py implements coverage-adaptive fusion. Select adaptive hybrid in dashboard. Notebook evaluates all standard queries for selected seed and writes results_extra_credit. It uses saved standard encoders only; cold-start dashboard uses non-neural representations. Original benchmark and extra-credit metrics are separate. No GitHub push.
