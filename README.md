# CricSelect XAI — Analytical Pipeline

The complete analytical engine behind the dissertation *"Explainable AI-Based Decision Support System for Optimal Team Selection and Performance Forecasting"*: 23 sequential Jupyter notebooks plus their shared Python modules, covering data preparation, player profiling, next-season forecasting, replacement recommendation, constrained team optimisation, and guarded natural-language explanation — across five Twenty20 leagues (IPL, PSL, BBL, CPL, T20 Blast) through the 2024 season.

This repository is one of three that make up the full project:

| Repository | Role |
|---|---|
| **[CricSelect-XAI](.)** *(this repo)* | The pipeline — every notebook that turns raw ball-by-ball data into the frozen artifacts the dashboard serves |
| [CricSelect-XAI-Backend](https://github.com/MateenA100/CricSelect-XAI-Backend) | The Flask API — imports `ilp_team_selector_module` and `knn_recommender_module` from this repo directly, and serves the frozen artifacts these notebooks produce |
| [CricSelect-XAI-Frontend](https://github.com/MateenA100/CricSelect-XAI-Frontend) | The React/Vite dashboard that visualises everything below |

**Every notebook is provided with its saved cell outputs intact** — every table, chart and printed metric can be read directly in GitHub's notebook viewer without installing anything or re-running a single cell. Re-execution is only necessary to regenerate results from scratch (see [Reproducing a run](#reproducing-a-run)).

## Contents

- [Repository layout note](#repository-layout-note)
- [Setup](#setup)
- [The pipeline, phase by phase](#the-pipeline-phase-by-phase)
- [Shared Python modules](#shared-python-modules)
- [How a forecast becomes a team on the dashboard](#how-a-forecast-becomes-a-team-on-the-dashboard)
- [Methodological guardrails baked into the code](#methodological-guardrails-baked-into-the-code)
- [Reproducing a run](#reproducing-a-run)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)

## Repository layout note

This repo needs to sit as a sibling folder — **named exactly `Notebooks`** — next to a clone of [CricSelect-XAI-Backend](https://github.com/MateenA100/CricSelect-XAI-Backend), because `backend/app.py` imports `ilp_team_selector_module` from it directly at runtime and needs it importable to unpickle `knn_recommender.pkl` (a pickled object needs its class importable from its original module path). If you only want to read or re-run the notebooks in isolation, this repo works standalone; the sibling-folder requirement only applies when running the dashboard backend against it. Full instructions live in the backend repo's [README](https://github.com/MateenA100/CricSelect-XAI-Backend#quick-start).

A `data/` folder is expected as a sibling of this repo too, and of the backend repo. The dissertation's full pipeline output — raw source match data, every intermediate CSV, and the final frozen artifacts — is ~860 MB with individual files over GitHub's 100 MB limit, so it isn't tracked here or in the backend repo. What's needed to run the dashboard, though, **is** on GitHub: **[CricSelect-XAI-Data](https://github.com/MateenA100/CricSelect-XAICricSelect-XAI-Data)** holds the small (~22 MB) subset of 31 frozen files the backend actually reads — clone it as `data` (`git clone https://github.com/MateenA100/CricSelect-XAICricSelect-XAI-Data.git data`) alongside this repo and the backend repo. The complete 862 MB dataset — needed only to re-run these notebooks from raw match data — is available separately, view-only, at **[Full dataset — OneDrive](https://1drv.ms/f/c/a1ca207090ab3bd2/IgCxX22aWBFEQoKbp0d79cO2AVd7JK2X-IwEaiue5qrqkOM?e=bqE92q)**.

## Setup

```bash
git clone https://github.com/MateenA100/CricSelect-XAI.git Notebooks
cd Notebooks
pip install jupyter pandas numpy scikit-learn xgboost catboost torch shap
jupyter notebook
```

Because every notebook's outputs are already saved, this is only needed to **re-run** the pipeline, not to read it. Two further things to know before re-executing anything:

- **Notebook 23 needs a local Llama-family model runtime** (e.g. `llama-cpp-python`) plus quantised model weights, which are not distributed in this repository due to size. Every other notebook runs on the packages listed above.
- **Run notebooks in numeric order.** Later notebooks read CSV/JSON/pickle artifacts written by earlier ones from `data/` — there is no orchestration script or Makefile chaining them; the execution order *is* the dependency graph, which is exactly why they are numbered.

## The pipeline, phase by phase

| # | Notebook | Dissertation §  | What it does |
|---|---|---|---|
| 1 | `03_preprocessing.ipynb` | 3.5 / 4.3 | Parses and standardises the raw five-league ball-by-ball match data (Cricsheet-format JSON/CSV for IPL, PSL, BBL, CPL, T20 Blast) into a common schema |
| — | `03_preprocessing_2leagues_stub_backup.ipynb` | — | **Historical two-league backup, non-executable.** Kept only as a development-history record of the project before it expanded from two to five leagues; not part of the active pipeline |
| 2 | `04_preprocessing.ipynb` | 4.3 | Exploratory data analysis over the standardised match data |
| 3 | `05_preprocessing.ipynb` | 3.6 / 4.4 | Constructs career-level features and targets; establishes the shared IPL/PSL holdout split |
| 4 | `06_preprocessing.ipynb` | 3.6 / 4.4 | Builds grouped cross-validation folds; sanity-checks the KNN and ILP mechanics against them |
| 5 | `06_5_standardization_fix.ipynb` | 3.6 | Corrects schema/standardisation inconsistencies found after Notebook 06 |
| 6 | `06_6_combine_5_leagues.ipynb` | 3.6 | Combines all five leagues into the single master dataset every later notebook builds on |
| 7 | `07_Kmeans.ipynb` | 4.6 | **Superseded.** Initial general K-Means player profiling at K=6 — kept for the development-history record documented in the dissertation's Appendix C, not the deployed model |
| 8 | `08_kmeans.ipynb` | 4.6 | **Final** general K-Means player profiling, K=4 (silhouette score 0.250) — this is the model the dashboard's K-Means Profiles page reads |
| 9 | `09_role_specific_kmeans.ipynb` | 4.6 | Three further K-Means models, one per cricket role population (batters/wicketkeepers, bowlers, all-rounders), for finer-grained style clustering |
| 10 | `10_RF_model.ipynb` | 4.5 | Iteration 1: an initial cross-sectional Random Forest next-season forecaster |
| 11 | `11_RF_enhancements.ipynb` | 4.5 | Feature and tuning refinements to the Iteration 1 model |
| 12 | `12_player_season_preprocessing.ipynb` | 3.6 / 4.7 | Builds the leakage-safe player-season panel used by every subsequent forecasting model — the dissertation's temporal-validation backbone |
| 13 | `13_player_season_RF.ipynb` | 3.8 / 4.7 | The player-season Random Forest, evaluated with rolling-origin (chronological) validation and an ablation study; also where the 8 missingness-indicator columns in `season_rf_indicator_utils.py` were first defined |
| 14 | `14_KNN_recommendation.ipynb` | 4.11 | Builds and validates the role-specific KNN replacement recommender (stability, neighbour-quality and 2024 outcome-validation checks) — produces the `KNNPlayerRecommender` object in `knn_recommender_module.py` |
| 15 | `15_ILP_team_selection.ipynb` | 4.12 | The initial Random-Forest-scored Integer Linear Program for team selection — produces `ilp_team_selector_module.py` |
| 16 | `16_model_comparison.ipynb` | 3.10 / 4.8 | Fair comparison of Logistic Regression, XGBoost, CatBoost, an MLP and an FT-Transformer against Random Forest and the dummy/previous-season baselines |
| 17 | `17_final_2024_holdout_evaluation.ipynb` | 4.8 | Evaluates every compared model, frozen, on the untouched 2024 holdout season; the point where the FT-Transformer is confirmed as the pre-selected primary model |
| 18 | `18_prepare_ft_forecasts_for_ilp.ipynb` | 4.10 / 4.12 | Prepares frozen FT-Transformer forecasts as the scored candidate pool for the final ILP |
| 19 | `19_ft_transformer_ILP_team_selection.ipynb` | 4.12 | The final FT-Transformer-informed ILP — produces the dissertation's reported league and cross-league XIs |
| 20 | `20_ft_ILP_sensitivity_and_random_baselines.ipynb` | 4.12 | Objective-weight sensitivity analysis and random-valid-team benchmarking (the 98.6th–99.9th percentile result) |
| 21 | `21_logistic_vs_ft_ILP_comparison.ipynb` | 4.12 | Re-runs the ILP scored by Logistic Regression instead of the FT-Transformer, to test whether the choice of forecasting model changes the selected XI |
| 22 | `22_FT_transformer_SHAP.ipynb` | 4.9 | Generates and validates SHAP explanations for all 711 final forecast records |
| 23 | `23_Llama_explanation_layer.ipynb` | 4.9 / 5.9 | The guarded hybrid explanation experiment: Python supplies verified prediction + SHAP evidence, a Llama-family model drafts the selector-facing summary, and an automatic validator decides whether to trust it |

## Shared Python modules

Four modules live alongside the notebooks specifically so their logic can be imported — by a later notebook, by the dashboard backend, or both — without re-executing an entire notebook end to end:

### `ilp_team_selector_module.py` — extracted from Notebook 15

The Integer Linear Program at the heart of team selection, built on `scipy.optimize.milp` (HiGHS solver). Every function takes its inputs as plain arguments (a candidate-pool DataFrame, a score column name, a constraints dict) — there are no notebook-specific globals, which is what makes it safely importable by the dashboard backend.

- **`ILP_CONSTRAINTS`** — the constraint set used everywhere in this project: an 11-player XI, role ranges (3–5 batters, 1–2 wicketkeeper-batters, 3–5 bowlers, 1–3 all-rounders), at least 5 bowling options (bowlers + all-rounders) and at least 6 batting options.
- **`OBJECTIVE_MODES`** — four documented weightings tried during development: RF Forecast XI (pure forecast score), Balanced Forecast XI (the primary mode: 0.70 forecast / 0.20 recent form / 0.10 reliability), Form XI, and Reliable XI.
- **`compute_mode_score(df, weights)`** — computes the weighted objective score, and *deliberately* only renormalises across the remaining weights when `recent_form_percentile` is missing for a player, rather than silently imputing a neutral value.
- **`check_feasibility(pool_subset, constraints)`** — a pre-flight check that explains in plain English *why* a candidate pool can't form a valid XI (too few players in a role, contradictory constraints, etc.) before the solver is even invoked. This is what the dashboard's live shortlist-optimiser endpoint calls to return a specific diagnosis instead of an opaque solver failure.
- **`build_and_solve_ilp(pool_subset, score_col, constraints, cross_league)`** — builds the constraint matrix and solves the binary integer program; returns the selected XI plus role/league counts, bowling/batting option counts, solver runtime, and solver version.
- **`generate_selection_explanations(...)`** / **`explain_strong_exclusions(...)`** — turn a solved ILP result into human-readable "why this player was picked" / "why this high-scoring player was left out" text, driven by predicted tier, recent form percentile, reliability, and role-constraint pressure.

### `knn_recommender_module.py` — the `KNNPlayerRecommender` class, from Notebook 14

Defined in a standalone `.py` file (not inline in a notebook cell) for the same reason: `joblib`/`pickle` can only reload a class instance if the class is importable from a real module path, which is what lets `knn_recommender.pkl` be loaded directly by the dashboard backend.

- **Role-population-aware by construction** — a player is only ever compared against candidates already restricted to their role population (batters/wicketkeepers, bowlers, or all-rounders), each with its own fitted scaler, feature set and precomputed reference distance distribution.
- **`recommend(...)`** — the core KNN search: role-matched by default, with optional same-league restriction, a minimum-reliability floor, and K-Means-style matching. Applies a **low-confidence warning** (Correction Step 8) whenever even the closest match falls below a 50% similarity threshold, so the dashboard never presents a weak match as a confident recommendation.
- **`similarity_score(distance, population)`** — converts a raw distance into a percentile against that role population's reference distribution, so "similarity" is always relative to real players, never an arbitrary 0–100 scale.
- **`feature_breakdown` / `why_similar` / `trade_offs` / `group_similarities`** — the per-feature explanation layer behind every recommendation card on the dashboard: which individual features are close, which are furthest apart, and whether a difference is favourable or not (explicitly framed as a trade-off, never a verdict on which player is "better").
- **`recommend_with_hybrid_rerank(...)`** — an optional, clearly-labelled *non-pure-KNN* mode that over-fetches candidates and re-ranks them by a blended similarity + forecast-ranking + reliability score, renormalising the blend weights (Correction Step 7) when a candidate has no forecast available rather than silently zero-filling it.

### `season_rf_indicator_utils.py` — from Notebook 13

A single reusable function, `add_missingness_indicators(df)`, reconstructing the 8 missingness-indicator columns (`has_batting_history`, `has_current_bowling`, `has_roll2_batting`, etc.) that Notebook 13 first built inline for the player-season Random Forest. Deliberately computed only from feature-side columns — never from role, league or the target — so it is safe to call on either side of a temporal train/validation split without leaking information. Reused by Notebook 16's fair model comparison, and available to any future serving code that needs the identical formula rather than a re-typed copy of it.

### `llama_human_evaluation_analysis.py` — from Notebook 23

Analyses **blinded** human-review workbooks for the hybrid Llama explanation layer. Reviewers score three anonymised explanation candidates (A/B/C) per player across six 1–5 dimensions — factual correctness, grounding, clarity, usefulness, uncertainty handling, conciseness — plus an overall preference, without knowing which candidate is which method. The mapping from `A`/`B`/`C` back to the real method name is stored in `data/llm_hybrid_human_evaluation_key.json` and is loaded by this script **only after** every review is complete, which is what keeps the human evaluation genuinely blinded rather than blinded in name only. It validates each submitted workbook's shape (90 evaluation rows, 30 preference rows, whole-number 1–5 scores) before aggregating, and writes the final production decision — deterministic SHAP-grounded templates, not the hybrid Llama output, because the automatic reliability gate was the deciding criterion and human evaluation was retained as supporting usability evidence, not a way to override it.

## How a forecast becomes a team on the dashboard

```
Notebooks 03 → 06.6      Raw match data → cleaned, standardised, five-league master dataset
Notebook 12               → leakage-safe player-season panel (rolling-origin ready)
Notebooks 08, 09          → frozen K-Means player profiles (general + role-specific)
Notebooks 13, 16, 17      → seven forecasting models compared; FT-Transformer frozen as primary
Notebook 14                → frozen KNN replacement recommender (knn_recommender.pkl)
Notebooks 18 → 21          → frozen ILP-selected league and cross-league XIs
Notebook 22                → validated SHAP explanations for all 711 forecast records
Notebook 23                → guarded hybrid Llama wording, gated by automatic + human validation
                                          │
                                          ▼
                    CricSelect-XAI-Backend reads every frozen artifact from data/,
                    and imports ilp_team_selector_module + knn_recommender_module
                    from this repo directly, to serve the CricSelect-XAI-Frontend dashboard.
```

## Methodological guardrails baked into the code

These aren't just dissertation prose — they're enforced in the notebooks and modules themselves:

- **Chronological rolling-origin validation, never a random split.** Earlier seasons train, later seasons validate, and 2024 is held out untouched until the final evaluation notebook. Notebook 12's player-season panel is built specifically to make this safe.
- **A frozen model stays frozen.** The FT-Transformer was selected in Notebook 17 on 2017–2023 development evidence; the untouched 2024 result (where Logistic Regression edged ahead on point estimate) is *reported*, not used to retroactively re-select the model — Notebook 21 exists specifically to test how much the ILP's selected XI would have changed if it had.
- **Validation is a precondition, not an afterthought.** Notebook 22's SHAP artifact is only considered valid if every Phase 8 check passes and the explained model's weights are provably unchanged since forecasting — the backend refuses to even start if this isn't true.
- **A missing value is never silently imputed.** `compute_mode_score` renormalises rather than zero-filling a missing recent-form percentile; `season_rf_indicator_utils.add_missingness_indicators` turns "this value is missing" into an explicit feature instead of hiding it.
- **The human evaluation in Notebook 23 is blinded by construction**, not just by instruction — the method key is a separate file opened only after scoring is complete (see [`llama_human_evaluation_analysis.py`](#shared-python-modules) above).

## Reproducing a run

1. Obtain `data/` (see [Repository layout note](#repository-layout-note)) and place it as a sibling of this repo.
2. Install the dependencies in [Setup](#setup).
3. Run notebooks **03 → 23 in numeric order** (skip the `_stub_backup` notebook — it is archival and not part of the active chain; run `07_Kmeans.ipynb` if you want the superseded K=6 history, but the pipeline's later notebooks depend on `08_kmeans.ipynb`, not `07`).
4. Notebook 23's full 30-player Llama evaluation additionally requires a local Llama-family model runtime; without one, the notebook still runs against its already-saved frozen results.

Because outputs are saved in every notebook already, this is only necessary if you want to regenerate `data/`'s contents yourself rather than inspect what's already there.

## Project structure

```
Notebooks/
├── 03_preprocessing.ipynb                              ┐
├── 03_preprocessing_2leagues_stub_backup.ipynb          │  Phase 1 — data preparation
├── 04_preprocessing.ipynb                               │  (see the pipeline table above
├── 05_preprocessing.ipynb                               │   for what each one does)
├── 06_preprocessing.ipynb                               │
├── 06_5_standardization_fix.ipynb                       │
├── 06_6_combine_5_leagues.ipynb                        ┘
├── 07_Kmeans.ipynb                                     ┐  Phase 2 — player profiling
├── 08_kmeans.ipynb                                      │
├── 09_role_specific_kmeans.ipynb                       ┘
├── 10_RF_model.ipynb                                   ┐  Phase 3 — forecasting models
├── 11_RF_enhancements.ipynb                             │
├── 12_player_season_preprocessing.ipynb                 │
├── 13_player_season_RF.ipynb                            │
├── 16_model_comparison.ipynb                            │
├── 17_final_2024_holdout_evaluation.ipynb              ┘
├── 14_KNN_recommendation.ipynb                             Phase 4 — replacement recommendation
├── 15_ILP_team_selection.ipynb                         ┐  Phase 5 — team optimisation
├── 18_prepare_ft_forecasts_for_ilp.ipynb                │
├── 19_ft_transformer_ILP_team_selection.ipynb           │
├── 20_ft_ILP_sensitivity_and_random_baselines.ipynb     │
├── 21_logistic_vs_ft_ILP_comparison.ipynb              ┘
├── 22_FT_transformer_SHAP.ipynb                        ┐  Phase 6 — explainability
├── 23_Llama_explanation_layer.ipynb                    ┘
├── ilp_team_selector_module.py                             Shared module (Notebook 15 → dashboard)
├── knn_recommender_module.py                                Shared module (Notebook 14 → dashboard)
├── season_rf_indicator_utils.py                             Shared module (Notebook 13 → Notebook 16)
├── llama_human_evaluation_analysis.py                       Shared module (Notebook 23's human-eval gate)
├── .gitignore                                               Excludes __pycache__/, .ipynb_checkpoints/, venvs
└── README.md                                                This file
```

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| A notebook's `pd.read_csv(...)` / `pd.read_json(...)` cell fails with a missing-file error | `data/` isn't present as a sibling folder — see [Repository layout note](#repository-layout-note) |
| `ImportError` when a later notebook tries to reuse `season_rf_indicator_utils` or another shared module | Run notebooks from *inside* this folder (module files are resolved relative to the notebook's own working directory), not from a different location |
| Notebook 23's Llama cells fail or hang | No local Llama-family model runtime is installed — this is expected without one; the notebook's already-saved outputs remain valid and readable regardless |
| `CricSelect-XAI-Backend`'s `app.py` raises `ModuleNotFoundError: No module named 'ilp_team_selector_module'` | This repo isn't cloned as a sibling of the backend repo, or was cloned under its own name (`CricSelect-XAI/`) instead of `Notebooks/` — see the [backend repo's README](https://github.com/MateenA100/CricSelect-XAI-Backend#quick-start) |
| Re-running Notebook 07 or the `_stub_backup` notebook produces different numbers than what's documented | Expected — both are intentionally superseded/historical; the dissertation's reported results come from `08_kmeans.ipynb` onward |
