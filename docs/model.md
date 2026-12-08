# Models

## The final model

<img src="../figures/out/model_diagram.png" width="760" alt="One network as boxes with layer sizes">

One network reads one stand at a time: up to 128 cells of 20 m, each seen on up to 48 dates of 2025. An observation is 19 values: 10 bands, 4 spreads of the 10 m pixels and 5 date features. Three fully connected layers of width 384 read every observation, and their outputs are averaged over the dates of a cell. Two layers read every cell, with the share of the cell that lies inside the polygon as one more input. The cells are pooled by mean and spread and, together with three stand-level numbers, read by two more layers. Three heads give the seven shares, the main species and pure or mixed. The network has 1,049,488 parameters and uses GELU. The class is [OpticalCompositionModel](../sat2puu/model.py) at width 384 with one extra layer per stage. The loss is on the shares (cross-entropy + Brier + 0.25 Huber), plus 0.25 main species and 0.1 pure or mixed.

Four such networks (seeds 42, 137, 271 and 314) are averaged. A threshold per species and one power, fitted on the calibration stands, then give the final shares. How the width, depth and inputs were chosen is in the [experiment log](experiments.md), what the model scores in [final results](results.md).

The rest of this page is from November 2026, before the national runs. It describes the notebook's teaching baseline and the earlier mean48 network: the same design at width 48, without the extra layers.

## Teaching baseline

Notebook 05 summarizes each scene across valid cells, then each season across dates.
Its 57 inputs are 18 channels × spring/summer/autumn plus three valid-date counts.
Training mean, fixed Ridge and random forest predict seven normalized registry shares.
The fixed split has 1,283 training / 117 west-validation stands, with a 5 km
centroid-to-validation-box exclusion. It is a small seen-development example.

## Existing mean48

The actual class is [OpticalCompositionModel](../sat2puu/model.py).
Input is `x[B,P,T,18]`, observation mask `[B,P,T]`, and actual DOY `[B,T]`.

1. Join 18 train-standardized values, 18 visibility flags and five date features.
2. A token MLP maps 41 inputs →48→48 learned features.
3. Average valid dates **within each cell**, then apply the cell MLP.
4. Combine cell mean, cell std and two support summaries; apply a stand MLP.
5. Independent heads return composition, main-species probabilities and a raw purity event.

The preserved product averages 26 such components and uses separately frozen
calibration/support policies. No weights are included. The `optical_mean` arm uses
neither attention nor masked pretraining. Optional temporal/reconstruction code in
the source does not mean it was part of the incumbent.

Composition training combines mixture cross-entropy, squared share error and Huber
error, with additional main-species and purity objectives. A 60/40 composition is not
60% confidence. Purity means a first-layer share ≥80% for one of six named species,
excluding OTHER. Registry coefficients are not verified crown-area or pixel truth.

## National training

mean48 is the model for the national run. The bounded studies of per-cell attention,
masked pretraining, a wider mean66, denser annual inputs and a whole-series MLP are
finished and none replaced it ([evidence](architecture_choice.md)). Start with one mean48 component (12,207 active
parameters) and compare width 96 (42,831) on the same groups, seed and inputs before
training the ensemble. The [national training decisions](national_training.md) hold
the plan and its open points.

What changes with the national data:

- Up to 128 cells per stand instead of 49. The model pools any number of cells, so
  the hidden width does not depend on the cap. One support summary is still scaled by
  `log(50)` from the 49-cell contract and exceeds 1 above 49 cells. Decide whether to
  keep it before the first national fit.
- More dates per stand: a median of 27 usable dates when both scenes of a window
  count, against at most 17 before. The model averages over any number of dates.
- New inputs need a new train-only scaler and new calibration. The preserved
  26-member product and its calibration stay as they are.

The historical training/scaling drivers and exact experiment records remain in the
local archive. They hard-code MPS in places; the published architecture source is not
itself a ready Rocket training launcher. CUDA/device, Slurm, batching and precision
choices need explicit implementation and measured comparison.

The architecture package is importable from the repository root with `uv run python -c "from sat2puu.model import OpticalCompositionModel"`. The project uses `package = false`; this local import does not install a distribution.
