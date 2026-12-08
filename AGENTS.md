# Working on sat2puu

Use Estonian or English naturally; course-facing material is generally English.
Keep code and names simple, and explain each data/model choice in the notebook.

## Project layout

- Start with notebooks/05_data_to_first_model.ipynb; 01 is the data catalogue and 04 the geometry audit.
- Use the pinned uv environment. Keep notebook code editable and large plotting/IO details in helpers.
- Install the versioned demo with tools/setup_demo_data.py. Data and model weights do not belong in Git; do not use Git LFS.
- sat2puu/model.py is the actual existing architecture source, not a new trained successor.

## Scientific boundaries

The final model is the four-network ensemble of 2 December 2026
([final results](docs/results.md)); the earlier 26-component mean48 model stays
preserved. The notebook Ridge/RF exercise is a seen-development teaching example, not a new benchmark.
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
Young stands (stage N) stay in the dataset with their stage and are left out of primary
training (decided 24 November 2026). Mean48 is the initial width. Stage ensemble
training in groups of 4–8. The raw cell values of all chosen scenes are on Rocket; the
[Rocket guide](rocket/README.md) gives their format, the checks done and what is missing.
Training on Rocket (setup per person, data selection, checks done on 1 December 2026 and
the first-run command) is in [Training on Rocket](docs/rocket_training.md). Train only on
eligible rows of the verified release roster. Calibration and test stay reserved.
Runs, results and the choices that follow from them are recorded in the
[experiment log](docs/experiments.md); update it after each batch of runs.

## Archive and operations

The original research history (datasets, models, reports, protocols and diaries) stays
in Osvald's local checkout, ignored by this clean team branch. Do not move, delete or
reinterpret frozen artifacts. Keep docs/research.md concise.

Check training once near ten epochs, then near completion; avoid repeated unchanged
progress polling.

Publication, external messages, spending and destructive actions need the user's
authorization. Rocket is shared and billed: submit jobs and write to GPFS only for agreed
work, and keep the project directory within the requested 1 TB. Data, model weights,
partner files and credentials stay out of Git.
