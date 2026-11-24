# Models: what is implemented and what is proposed?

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
