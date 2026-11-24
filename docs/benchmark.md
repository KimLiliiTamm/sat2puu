# Current comparison contract

Compare **Liis's full XGBoost recipe retrained on corrected Sentinel-2 extraction**
with **our own mean48 neural network**, using shared stand IDs and registry
targets. Each method keeps its own features, masks, time representation and
preprocessing. Matching feature counts or recreating the old acquisition error
is unnecessary. The supplied old-source XGB/RF remain historical references.
We will not request more material from Liis for this comparison.

## Shared evaluation

The current SR2 benchmark has 1,696 fixed held stands. The small fit uses the
original 8,586 stands; all are nested in the 30,000-stand fit. NN epoch selection
uses the original 1,279 validation stands. Additional stands from those geographic
validation blocks enter only the final refit. The final fit may include validation
after model choices freeze; held stands never enter fitting or preprocessing.

This preserves Liis's original 5 km block split for the matched comparison.
It is a previously inspected benchmark, not a fresh nationwide final test.
The Estonia-wide split of the [national training](national_training.md) is a
separate choice; keep all histories and physical duplicates together when
building that roster.

Composition is primary: equal-stand mean half-L1 in percentage points, lower is
better. The current single-seed results are:

| Fitting stands | Corrected-source Liis-recipe XGB | Our NN | NN error reduction |
|---:|---:|---:|---:|
| 8,586 | 28.76 pp | 23.95 pp | 16.7% |
| 30,000 | 26.33 pp | 21.24 pp | 19.3% |

The paired 39-block intervals support both composition differences. They describe
held-sample uncertainty for these fixed fits, not training-seed variance or
nationwide performance. The reported dominant species is the composition argmax.

## Reading the thesis's dominant-species accuracies

Thesis Table 4.9 (p. 43) reports 87.0% for EXP038 on the pure-stand cohort (leading
share >= 80%), versus 62.0% for EXP049 on the expanded pure+mixed cohort. Page 44
reports 63.7% for dominant species derived from EXP076 composition regression.
These are different tasks, models and cohorts. The current 77.8% is our 30k refit
of Liis's full composition recipe with new extraction, not her published 87% model.
Our 79.7% compares to that 77.8% on the same 1,696 held stands; it does not establish
superiority over 87% on a different pure-stand benchmark. The 61.36% on the original
slide 6 was the actual EXP049 on a separate 678-stand subset, not the full 1,696
thesis point estimate. Source: the thesis, pp. 15–16 and 43–44. The exact
reconciliation is kept in the local research archive.

The October comparison directly tested Liis's supplied **EXP038 classifier** on
614 supported pure stands held out from both systems. It scored 529/614 (86.16%),
and the 26-member mean48 ensemble's dedicated dominant head scored 558/614
(90.88%). The paired difference was +4.72 percentage points, with a 95% interval
of +0.83 to +8.76 across 31 spatial blocks. The same ensemble's composition
argmax scored 547/614 (89.09%). All 26 individual dominant heads exceeded
EXP038's point estimate on those same stands. The systems had different
training cohorts. Liis's published 87.0% and the supplied model's replay
of 86.75% refer to all 1,510 original test stands.

Only 32 of the 1,510 are in the current single-component held predictions, and
741 are in the 30k fit. On the 709 pure stands within the separate current SR2
benchmark the 30k NN and corrected composition XGB scored 92.81% and 90.27%
using composition argmax. The local research archive
(`reports/pre_rocket_review_2026-11-17/`) records both comparisons, a stage
breakdown and the historical ensemble-size experiment.

## Component experiments and the final ensemble

The single-NN experiments develop and compare the component; they do not cancel
the planned final ensemble. The current dataset is SR2, not a completed
Estonia-wide 15-county roster. A prospective construction is 15 county-withheld
folds × 2 seeds = 30 members. Neither that roster nor a 30-member fit is frozen or
completed, and the single-component score is not an ensemble score. The
[national training decisions](national_training.md) start with 4–8 members.

A fixed random outer calibration/test split can coexist with county folds inside
the development pool: no member may train on any outer calibration/test stand.
All 30 members can then average their seven composition shares on the outer test.
County out-of-fold predictions within development may use only the two members
that withheld that county; averaging the other 28 would reuse training examples.
Calibrate the actual final averaged predictor separately. If county-fold members
are refitted on all counties, their intended subset diversity changes; that must
be an explicit final recipe rather than an accidental consequence of refitting.
The benefit of additional members should be checked on validation; 30 is a coherent
construction, not an established optimum or guaranteed gain.

## Data checks completed on 14 November 2026

- All 31,696 stand IDs, targets, geometries and actual model inputs join correctly.
  Fitting/held roles are disjoint and the small fit is nested in the large fit.
- No physical duplicate histories cross roles under the audited criterion.
  Small polygon-edge slivers contain no shared XGB 10 m sampling centers.
- Every stand has genuine optical support. Corrected XGB uses metre-based
  EPSG:3301/10 m centers and per-pixel indices before averaging. NN uses its own
  native 20 m centers, the 49-cell cap, real dates and masks; its spectra do not
  come from Liis's defective historical CSVs.
- Both methods' fitting-only imputer/scaler statistics independently reproduce.
  Held targets do not enter predictors. Liis's pooled soil-category vocabulary
  is retained as an unsupervised schema convention, not target encoding.

Registry age remains a label-quality limitation: the original metadata matched
in the available registry extract is dated 2022; 59 original IDs lack inventory
metadata there. Extras are dated 2022–2025. Satellite imagery is from 2025.
These checks establish data/pipeline consistency, not current field truth.
Original evaluation labels remain fixed rather than filtered after seeing scores.

Existing data, models, product and calibration were not changed by this audit.
Full checks and reproducible scripts are kept in the local research archive
(`reports/data_split_check_2026-11-14/`); earlier acquisition and training receipts
remain immutable. New input contracts require their own preprocessing fit and
calibration before replacing a deployed model.
