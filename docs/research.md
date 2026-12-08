# Research notes

October and November 2026, before the national runs. What was learned on the national
data is in the [experiment log](experiments.md) and [final results](results.md).

This is the short team-facing summary. Full protocols, source snapshots, failed runs,
exact commands and detailed diaries remain in the original local research archive.
No historical run dumps or fitted models are uploaded to this repository.

## What has been learned

- Masking, correct reflectance scale/offset and geographic separation matter. Random
  scene-row splitting can leak the same stand/history across training and validation.
- The current incumbent is mean48: a small date-aware per-observation MLP with masked
  date/cell pooling and independent composition/classification heads. Model complexity
  by itself did not establish gains.
- A matched feature comparison across three seen development regions/two seeds kept
  all 18 inputs. Raw10 was close but did not meet every noninferiority guard; the
  selected-six and added-index variants were worse under that recipe.
- A small native-10m 2×2 CNN pilot did not meet its expansion guards. This does not rule
  out broader spatial models; it did not justify extending that specific pilot.
- More training stands previously helped; saturation was not established. Better
  dated labels, winter support, geography and rare species remain useful directions.
- Center membership recovers substantial geometric support, especially for narrow
  stands. It does not automatically improve labels, optical quality or calibration.

## Current notebook run

The acquisition example is real but both fixed first-calendar dates are cloudy.
The existing 1,400-stand baseline slice stays separate. Fixed west validation gives
1,283 training /117 validation stands and 57 features. The two CPU fits take less
than a second locally. Ridge did better than RF here, but this is not a matched
comparison with the incumbent NN or Lille's historical benchmark.

The original numeric outputs were preserved while adding acquisition and architecture
explanation. Main/portable reruns agreed to floating-point rounding; all seven native
figures matched. Cache reuse was verified with HTTP/remote raster opening forbidden;
26 remote HEAD checks passed. Refresh and fallback implementations were inspected,
but their unexercised branches are not claimed as tested.

## Next

The national dataset and training plan is in [national_training.md](national_training.md).
Freeze the model and policies, then calibrate and evaluate before updating the coordinate app.

Current outputs are stand estimates. Fine-resolution species maps, exact mixtures,
present-day field truth and per-subgroup confidence guarantees are not established
by these teaching examples. OTHER means other tree species, not a non-forest label.
