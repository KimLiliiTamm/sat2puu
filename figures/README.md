# Charts of the final model (2 Dec 2026)

36 charts of the final ensemble (four networks, width 384, correction penalty 1) on the 46,828 test stands, the held-out sets, training and the experiments. Each picture is the graphic alone; its headline, subtitle and note (counts, intervals, definitions) are in `out/captions.json` and in the gallery.

Open `index.html` from disk for the gallery. `out/contact_sheet_1.png` to `_3.png` show the whole set at a glance.

## Rebuild

From the repository root:

```
bash figures/build_all.sh
```

It runs every `fig_*.py` (about 35 s on the Mac), then `contact_sheets.py` and `build_gallery.py`. Every script uses `style.py` (colours, type, names, loaders) and writes `out/<name>.png` (200 dpi) and `out/<name>.svg`. Most scripts assert their numbers against `final_metrics.json` or the other sources below and stop if they disagree. The gallery and contact sheets follow the theme order in `gallery_order.json`; a new chart has to be added there.

Sources: "store" is `data/final_ensemble/store.sqlite` (scored stands, read with `style.load_scored`), "metrics" is `data/final_ensemble/final_metrics.json`. Both come with the demo's data bundle (`python -m demo.setup_data --download`). The small inputs that are not in that bundle (the four networks' training logs, two experiment result files, the 17-stand year test, a simplified county outline) are in `figures/data/`. The map pictures' SVG files are megabytes of small squares and stay out of Git; their PNGs are the ones to use.

## Dark versions for the slide deck

`deck/` holds four charts redrawn in the look of the team's final presentation (its dark greens, a serif face, and the names of its results slide: "Final model", "Our XGBoost model", "composition error"): `error_by_species_count`, `error_by_stage_and_label_age`, `confidence_curves` and `progress_steps`. Each picture in `deck/out/` is a whole 16:9 slide (1920 x 1080 px) with a transparent background: place it over the full slide and the deck's frame and panel show through. Rebuild one with `.venv/bin/python figures/deck/fig_<name>.py`; the colours and the box the plot fills are in `deck/deck_style.py`. `build_all.sh` does not run these, and a further chart needs its own script there.

## Show these first

1. `models_headline`: the result in one picture.
2. `confidence_curves`: what the confidence label means for the error.
3. `held_out_sets`: the lead holds on squares, benchmark and young stands.
4. `map_error_and_confidence`: no weak region, and the model knows where it errs.
5. `progress_steps`: how we got from 17.9 to 14.4 pp.

## The charts

Results and model comparison

| Chart | Shows | Sources |
|---|---|---|
| `models_headline` | Test share error of the five models as bars | store, metrics |
| `held_out_sets` | Network against XGBoost (ours) on test, held-out 5 km squares, benchmark and young stands, with bootstrap bands | store (test, blocks, benchmark, young), metrics |
| `difference_bells_models` | Density of predicted minus register share per species for the network and both XGBoosts | store |
| `paired_improvement` | Per stand, XGBoost's error minus the network's: 69 % of stands are closer with the network | store, metrics |
| `error_within` | Cumulative share of stands within a given error, three models | store |
| `error_by_stand_size` | Mean error by stand size in cells, three models | store, metrics |
| `error_by_species_count` | Mean error by number of register species, network and XGBoost (ours) | store |
| `error_by_stage_and_label_age` | Heatmap of mean error by development stage and inventory year | store, metrics |
| `per_species_quality` | R² per species for the three models | store, metrics |
| `main_species_accuracy` | How often the predicted main species is the register's, by model and by species | store, metrics |

Error and confidence

| Chart | Shows | Sources |
|---|---|---|
| `confidence_curves` | Three overlapping density curves of stand error for high, medium and low confidence | store, metrics |
| `confidence_bells` | Three bells of predicted minus register share per species, by confidence | store, metrics |
| `error_by_confidence` | The same error densities as ridges, with the mean of each level | store |
| `confidence_calibration` | Expected against observed error in ten groups, with the diagonal | store, metrics |
| `coverage_curve` | Mean error when keeping only the most confident X % of stands | store, metrics |
| `main_species_by_confidence` | Main-species agreement by confidence level (99.8 / 88.9 / 64.8 %) | store, metrics |
| `spread_vs_error` | Mean error in ten groups by how much the four networks disagree | store |
| `error_distribution` | Histogram of stand error, banded at 10 and 20 pp, median and mean marked | store, metrics |
| `error_by_species_ridges` | Error densities for stands with 1 to 5+ register species | store |

Species and maps

| Chart | Shows | Sources |
|---|---|---|
| `share_scatter_species` | Register share against predicted share per species, seven column-normalised heatmaps with R² | store, metrics |
| `share_reliability` | Mean register share for each predicted-share group, per species | store, metrics |
| `main_species_confusion` | Register main species against the model's, % of each row | store, metrics |
| `composition_by_county` | Average species composition per county, register and model | store, metrics |
| `map_error` | Mean share error per 10 km square | store, metrics, `data/counties_3301.geojson` |
| `map_confidence` | Mean expected error per 10 km square, same scale | store, county outlines |
| `map_error_and_confidence` | The two maps side by side | store, county outlines |
| `map_main_species` | Most common main species per 5 km square, register and model | store, county outlines |

Training and experiments

| Chart | Shows | Sources |
|---|---|---|
| `model_diagram` | One network as boxes, with layer sizes and parameter counts | `sat2puu/model.py` |
| `data_overview` | Stands by role, cells per stand and clear days per test stand | store, metrics, `data/training/member_00_seed42/run_history.json` |
| `progress_steps` | Waterfall of the kept changes on validation, 17.86 to 14.42 pp | metrics, `docs/experiments.md`, `data/experiments/batch78_result.json` |
| `width_and_depth` | Validation error by width, original depth against one extra layer per stage | `docs/experiments.md`, `batch78_result.json` |
| `ensemble_size` | Error by number of networks averaged, study (validation) and final ensemble (test) | `data/experiments/study_result.json`, `docs/experiments.md`, store, metrics |
| `correction_tradeoff` | Test error against false-pure rate for each correction penalty | store, metrics |
| `training_curves` | Validation error per epoch for the four final networks | `data/training/`, metrics |
| `training_loss_terms` | Training loss and validation error of one network, after the kept epoch shaded | `data/training/member_00_seed42/`, metrics |
| `year_transfer` | 17 test stands scored with 2023, 2024, 2026 and demo-picked 2025 imagery | `data/year_transfer/`, store |

`data/` here means `figures/data/`.
