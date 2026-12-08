# Selected course architecture: mean48

October and November 2026: why the mean-pooling network was chosen over the
alternatives tried then. The final model is this design at width 384 with one
more layer per stage ([the model](model.md)).

**14 November ensemble clarification:** the one-component experiments are the
development and matched-comparison stage. The final ensemble remains the goal.
15 county folds × 2 seeds = 30 members is a prospective construction, not an
executed/frozen national roster; it can coexist with random outer calibration/
test roles if those stands are excluded from every member. See the current
[benchmark contract](benchmark.md#component-experiments-and-the-final-ensemble).
The dated choices below do not establish a measured 30-member result.

Decision date: 26 October 2026. We select one date-aware hierarchical set network
for the time-limited course project and close temporal architecture search for
this scope. This records a design decision; it does not create a new fitted model.

## The network

Each stand supplies cells, actual observation dates and a validity mask. The input
keeps the ten optical bands plus the existing eight native 10 m spread/support
summaries. The shared observation MLP receives 18 scaled values, 18 visibility flags
and 5 day-of-year features: 41 -> 48 -> 48 with GELU. Masked dates are averaged inside
each cell; a 48 -> 48 cell MLP is followed by cell mean/std and two support summaries.
A 98 -> 48 stand MLP feeds separate composition, dominant-species and named-purity
heads. There are 12,207 active supervised parameters. Keep the documented weighted
multitask loss. The selected path has no attention, CNN or self-supervised pretraining.

It already learns season-dependent features before averaging. It is not a raw
annual spectral mean. It cannot explicitly exchange information between dates
before pooling or locate individual species inside a mixed stand.

## Why select it?

The completed matched pilot covered Alutaguse, Parnu and West at seed 42 using the
same sparse optical18 inputs. Accuracy and fixed-seven F1 pool 2,254 unique-main-label
rows; strict-mixed false concentration uses 619 rows. Share error is half summed
absolute composition error, averaged equally over regions.

| Variant | Share error, pp | Main accuracy | Macro F1 | False-pure in mixed stands |
|---|---:|---:|---:|---:|
| **mean48** | **24.44** | 76.00% | 0.657 | **2.91%** |
| Wider mean66 | 24.77 | 76.31% | 0.668 | 3.39% |
| Per-cell attention | 24.70 | 76.66% | 0.666 | 3.39% |
| Attention + SSL | 24.38 | 76.40% | 0.673 | 4.52% |

Attention slightly improved classification but worsened composition. The tiny
composition gain with SSL came with more false concentration. Both failed the
prespecified joint expansion criteria. A separate scene-first PSE/L-TAE follow-up
improved classification to 77.68%/F1 0.696 but worsened share error to 25.18 pp and also
failed its expansion criteria. The wider mean did not justify added capacity.

These are development comparisons, not statistical proof that all Transformers
are inferior. The old temporal arm is one residual self-attention block, not a
deep stacked Transformer. Dense full-year inputs were untested at the original
26 October decision; the bounded 28 October follow-up is recorded below. Historical
attention/SSL fit-replay campaigns took about 1.87/2.09 times mean48 time, including
different stopping epochs; those ratios are not controlled throughput measurements.
The choice prioritizes a working joint system and remaining implementation time.

Literature-family agreement is not a matched comparison with published models.
For example, [Mouret et al.](https://arxiv.org/html/2408.08887v2) feed a whole
740-feature interpolated two-year trajectory into a 1.4M-parameter MLP with
BatchNorm; our 12,207-parameter component encodes each observation before pooling.
Those are materially different hypotheses. Our width66 and shallow-attention
pilots do not establish that the published full-trajectory MLP or TempCNN would
lose on our task. The selected architecture is a justified deadline choice,
not an established optimum or a synthesis proven to dominate earlier methods.

## What we build next

Develop with one mean48 component, then perform one final refit after recipe freeze.
The historical 26-member ensemble is 13 geographic folds x 2 seeds; it is a reference,
not a requirement to train 26 new models. A new single fit does not inherit its score
or calibration.

Before larger acquisition, freeze a dated stand/imagery manifest, all-history
grouping and fresh geographic roles. For new data use the agreed center membership,
at most 49 sampled 20 m cells (the national design has since raised this to 128)
and native 10/20 m optical18 representation. Denser annual
dates are a bounded data study with the same network. Changed inputs require a new
scaler and calibration. About 100k suitable stands is a scale target, not a proven
optimum or a condition for completing the course project. The comparison with
Liis’s recipe retrained on our own Sentinel-2 extraction is on the
[benchmark page](benchmark.md). On 13 November the promised new large RF/XGBoost refits were
removed from the scope. Next work focuses on NN scale-up,
calibration and evaluation; the existing benchmark does not identify an isolated
architecture effect or establish a future national score.

Exact source snapshots, protocols, original failures, per-region metrics and audit
receipts remain in the local research archive. Source summaries there:
`reports/frontier_v4/pilot_complete_report_01.json`,
`reports/frontier_v4/scene_first_stage1_complete_report_02.json`, and the independent
audits/decision under `reports/architecture_decision_2026-10-26/`. No new fits or
acquisition were needed to make this decision.

## 28 October follow-up: annual inputs and whole-series MLP

A fixed smaller comparison used 2,000 West stands for inner training, 400 Center
stands for validation, and 600 Pärnu stands held out from fresh 2,400-stand refits.
All three regions were already seen in development. The old observations/cells/
targets replayed exactly; annual inputs increased valid cell-dates by 49.91%.

| Recipe | Half-L1, pp | Main accuracy | False concentrated /155 mixed stands |
|---|---:|---:|---:|
| **Sparse mean48** | **35.58** | 63.16% | **4** |
| Annual mean48 | 35.68 | 62.82% | 13 |
| Sparse whole-series MLP | 34.31 | 63.50% | 18 |
| Annual whole-series MLP | 41.32 | 54.16% | 14 |

The 379,727-parameter whole-series MLP jointly packs each cell's chronological
trajectory; it is not an exact interpolated-paper reproduction. Its sparse mean
gain was 1.271 pp, but the paired 5 km interval crossed zero and mixed-stand error
and false concentration worsened. No candidate passed the prospective joint gates.
The four configurations/eight phases took 9.34 minutes locally; independent
metric, source and receipt verification passed. These smaller-cohort scores must
not be compared directly with the earlier table or the 26-member product.

Mean48 remains the default. Complete evidence in the local archive:
`reports/dense_annual_pilot_2026-10-28/result.md`.

## Larger sparse follow-up: decision retained

The ordering could differ at larger scale, so one more comparison was run.
One additional cached-data pair retained the exact 400 Center validation and 600
Pärnu held stands, adding 6,000 training stands from ten other development areas
after the full-box 5 km purge. Inner training used 8,000; fresh refits used 8,400.
Quantity, training geography, equal-region weights and batch size changed together.

| Model | Half-L1, pp | Main accuracy | Fixed-7 F1 | False concentrated /155 |
|---|---:|---:|---:|---:|
| **mean48** | **27.54** | **75.72%** | **0.599** | **8** |
| Whole-series MLP | 30.44 | 68.93% | 0.541 | 16 |

The whole-series model is 2.908 pp worse, with a paired 95% interval of
[+0.659, +5.245] pp. Mixed-stand error and all classification/concentration guards
also favour mean48. The two-model/four-phase run took 10.67 minutes locally, with
12.68 GB peak process RSS and exact saved-checkpoint replay. Mean48 reached the
128-epoch recipe cap and selected 124; the candidate stopped after 54 inner epochs,
selecting 34. Neither fit hit its wall-time limit.

**Keep mean48 and close these architecture checks.** The larger recipe improves
both models on the common held cohort, but mean48 improves more. This is useful
evidence for the practical choice, not a pure quantity effect, a 100k forecast,
or proof against other temporal architectures. The current 26-member product and
its calibration remain unchanged. Priorities before scaling are dated/stable labels,
an explicit input/quality contract, fresh geographic roles, matched full-training
RF/XGBoost controls and separate calibration. Evidence in the local archive:
`reports/larger_sparse_confirmation_2026-10-28/result.md`.
