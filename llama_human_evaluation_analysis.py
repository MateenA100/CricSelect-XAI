"""Analyse completed blinded Llama human-review workbooks.

Reviewers must save completed copies in data/llm_human_reviews/*.xlsx.
The method key is opened only here, after all human scores are complete.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd().resolve()
if ROOT.name.lower() == "notebooks":
    ROOT = ROOT.parent
DATA = ROOT / "data"
REVIEWS = DATA / "llm_human_reviews"

SCORE_COLUMNS = {
    "Factual correctness (1-5)": "factual_correctness",
    "Grounding (1-5)": "grounding",
    "Clarity (1-5)": "clarity",
    "Usefulness (1-5)": "usefulness",
    "Uncertainty (1-5)": "uncertainty",
    "Conciseness (1-5)": "conciseness",
}


def load_method_key():
    with (DATA / "llm_hybrid_human_evaluation_key.json").open(encoding="utf-8") as handle:
        rows = json.load(handle)
    return {
        (row["player"], row["league"], label): row[label]
        for row in rows
        for label in ("A", "B", "C")
    }


def validate_review(path: Path):
    evaluation = pd.read_excel(path, sheet_name="Evaluation")
    preferences = pd.read_excel(path, sheet_name="Preferences")
    expected_eval_rows = 90
    expected_pref_rows = 30
    if len(evaluation) != expected_eval_rows:
        raise ValueError(f"{path.name}: expected {expected_eval_rows} evaluation rows, found {len(evaluation)}")
    if len(preferences) != expected_pref_rows:
        raise ValueError(f"{path.name}: expected {expected_pref_rows} preference rows, found {len(preferences)}")
    for column in SCORE_COLUMNS:
        numeric = pd.to_numeric(evaluation[column], errors="coerce")
        if numeric.isna().any() or not numeric.between(1, 5).all() or not np.allclose(numeric, np.round(numeric)):
            raise ValueError(f"{path.name}: column '{column}' must contain whole-number scores from 1 to 5")
        evaluation[column] = numeric.astype(int)
    choices = preferences["Preferred A/B/C"].astype(str).str.strip().str.upper()
    if not choices.isin(["A", "B", "C"]).all():
        raise ValueError(f"{path.name}: every preference must be A, B or C")
    preferences["Preferred A/B/C"] = choices
    return evaluation, preferences


review_files = sorted(
    path
    for path in REVIEWS.glob("Reviewer_*.xlsx")
    if path.stem.lower().endswith(("_complete", "_completed"))
)
if not review_files:
    print(
        "HUMAN EVALUATION PENDING: place completed reviewer workbooks in "
        f"{REVIEWS} and run this file again. No result artifact was written."
    )
else:
    method_key = load_method_key()
    evaluation_frames = []
    preference_frames = []
    for path in review_files:
        evaluation, preferences = validate_review(path)
        reviewer = path.stem
        evaluation["reviewer"] = reviewer
        preferences["reviewer"] = reviewer
        evaluation["method"] = [
            method_key[(player, league, candidate)]
            for player, league, candidate in zip(
                evaluation["Player"], evaluation["League"], evaluation["Candidate"]
            )
        ]
        preferences["preferred_method"] = [
            method_key[(player, league, candidate)]
            for player, league, candidate in zip(
                preferences["Player"], preferences["League"], preferences["Preferred A/B/C"]
            )
        ]
        evaluation_frames.append(evaluation)
        preference_frames.append(preferences)

    evaluation_all = pd.concat(evaluation_frames, ignore_index=True)
    preferences_all = pd.concat(preference_frames, ignore_index=True)
    renamed_scores = list(SCORE_COLUMNS.values())
    evaluation_all = evaluation_all.rename(columns=SCORE_COLUMNS)
    evaluation_all["overall_mean"] = evaluation_all[renamed_scores].mean(axis=1)

    summary = evaluation_all.groupby("method")[renamed_scores + ["overall_mean"]].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    preference_counts = (
        preferences_all.groupby("preferred_method")
        .size()
        .rename("preference_count")
        .reset_index()
        .rename(columns={"preferred_method": "method"})
    )
    summary = summary.merge(preference_counts, on="method", how="left")
    summary["preference_count"] = summary["preference_count"].fillna(0).astype(int)
    summary["preference_rate"] = summary["preference_count"] / len(preferences_all)

    automatic = json.loads((DATA / "llm_baseline_vs_hybrid_comparison.json").read_text(encoding="utf-8"))
    hybrid_decision = json.loads((DATA / "llm_hybrid_deployment_decision.json").read_text(encoding="utf-8"))
    selected_method = "deterministic_template"
    decision = {
        "decision": "deterministic_template_selected_for_production",
        "reason": (
            "The hybrid Llama design improved on the original baseline but did not meet the pre-declared "
            "automatic reliability thresholds. Human evaluation is retained as usability evidence and cannot "
            "override the failed grounding/reliability deployment gate."
        ),
        "selected_method": selected_method,
        "reviewer_count": len(review_files),
        "review_files": [path.name for path in review_files],
        "automatic_comparison": automatic,
        "automatic_acceptance_thresholds": hybrid_decision["acceptance_thresholds"],
        "automatic_acceptance_passed": hybrid_decision["automatic_acceptance_passed"],
        "human_evaluation_summary": summary.to_dict("records"),
        "full_711_llama_run": "NOT PERFORMED - failed pre-declared automatic deployment gate",
        "production_artifact": "llm_template_explanations_all711.json",
    }

    summary.to_csv(DATA / "llm_human_evaluation_summary.csv", index=False)
    evaluation_all.to_csv(DATA / "llm_human_evaluation_scores_unblinded.csv", index=False)
    preferences_all.to_csv(DATA / "llm_human_evaluation_preferences_unblinded.csv", index=False)
    with (DATA / "llm_human_evaluation_results.json").open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary.to_dict("records"), "reviewer_count": len(review_files)}, handle, indent=2)
    with (DATA / "llm_final_deployment_decision.json").open("w", encoding="utf-8") as handle:
        json.dump(decision, handle, indent=2)

    print(f"Human evaluation complete: {len(review_files)} reviewer workbook(s) validated.")
    print(summary.to_string(index=False))
    print("Final decision: deterministic SHAP-grounded template retained for production.")
