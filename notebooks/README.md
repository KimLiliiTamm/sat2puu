# Notebooks

Start with **05_data_to_first_model.ipynb**. It walks from actual cached public
acquisition through preprocessing, a geographic split and small baselines, then
explains the current NN and the proposed next comparison. Core code is visible;
longer setup/grid details are folded and plotting lives in editable helpers.

**01_forest_data_exploration.ipynb** is the concise visual data reference.
**04_polygon_membership_audit.ipynb** examines retained geometry counts.

From the repository root:

```bash
uv sync --locked --group notebook
uv run python tools/setup_demo_data.py --download
```

Select the root `.venv` in VS Code. Saved outputs are readable without execution;
Run All reruns the calculations. Notebook 05 fits only two small CPU baselines.
Data acquisition defaults to cache reuse; no continuously running server is needed.

Use a named copy or a branch for your edits. Do not run old notebook generators over
user changes. Data/model files stay outside Git; use the versioned Release asset.
See [data notes](../docs/data.md) and [model notes](../docs/model.md).
