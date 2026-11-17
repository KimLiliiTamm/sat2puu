# Working on sat2puu

Use Estonian or English naturally; course-facing material is generally English.
Keep code and names simple, and explain each data/model choice in the notebook.

## Project layout

- Start with notebooks/05_data_to_first_model.ipynb; 01 is the data catalogue and 04 the geometry audit.
- Use the pinned uv environment. Keep notebook code editable and large plotting/IO details in helpers.
- Install the versioned demo with tools/setup_demo_data.py. Data and model weights do not belong in Git; do not use Git LFS.
- sat2puu/model.py is the actual existing architecture source, not a new trained successor.

## Scientific boundaries

The current product remains the preserved 26-component mean48 model. The notebook
Ridge/RF exercise is a seen-development teaching example, not a new benchmark.
Registry shares are stand-level coefficients, not pixel truth or confidence.
Composition and main-species probabilities are different outputs; calibration is separate.

Keep all dates/history of one stand together and separate geography before fitting
preprocessing. Future center-inside/on-boundary sampling is distinct from the frozen
model's historical full-20m-cell policy. Do not inherit calibration after changing inputs.

Use a finite prospective plan before new acquisition/training campaigns. Start with a
small useful pilot; expand only after a meaningful signal. Preserve failures, sources,
commands and decisions. Do not reuse seen test geography as a fresh final test.
For national work, follow the [dataset and training decisions](docs/national_training.md).
Use the team's existing GPFS reference data to prepare and verify the full dataset
before training. Preserve raw first-layer rows and use every valid coefficient.
Retain eligible young stands and their stage in the dataset for the pending model
decision. Mean48 is the initial width. Stage ensemble training in groups of 4–8.

## Local archive and operations

The original local research branch is codex/sentinel2-frontier-v4. Its datasets,
models, reports, protocols and detailed diaries remain local at their original paths,
ignored by the clean team branch. Do not move/delete or reinterpret frozen artifacts.
Main environment files keep their existing versions. Update local RESEARCH_STATE.md
and diaries when working in that original checkout; keep docs/research.md concise.

Use GPT-6.1 Sol high/xhigh for substantial independent subagent work; do not substitute
GPT-6 Sol. Keep the turn open during authorized work or compute waits. Check training
once near ten epochs, then near completion; avoid repeated unchanged progress polling.

Publication, external messages, spending and destructive actions need applicable user
authorization. This cleanup authorized this repository and its demo-data Release only.
No HPC jobs or extra credit were requested. Keep project storage within 100 GB unless
a later scope explicitly changes the budget. Preserve local credentials and partner files.
