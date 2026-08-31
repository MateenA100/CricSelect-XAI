"""
Reusable construction of the 8 missingness-indicator columns used by
Notebook 13 (player-season Random Forest) and Notebook 16 (fair model
comparison). These columns are NOT present in season_rf_dataset.csv on
disk - Notebook 13 built them inline, once, and this module gives every
later notebook (and, eventually, deployment/serving code) a single place
to reconstruct them identically rather than re-typing the formula.

Deterministic and computed purely from feature-side columns - never from
role/league/target - so it is always safe to call before or after a
temporal train/validation split.
"""

MISSINGNESS_INDICATOR_COLUMNS = [
    'has_batting_history', 'has_bowling_history', 'has_current_batting', 'has_current_bowling',
    'has_roll2_batting', 'has_roll2_bowling', 'has_roll3_batting', 'has_roll3_bowling',
]


def add_missingness_indicators(df):
    """Returns a copy of df with the 8 indicator columns added (identical
    formula to Notebook 13's Phase 5). Does not mutate the input frame."""
    out = df.copy()
    out['has_batting_history'] = (out['career_matches_batted'] > 0).astype(int)
    out['has_bowling_history'] = (out['career_matches_bowled'] > 0).astype(int)
    out['has_current_batting'] = (out['current_matches_batted'] > 0).astype(int)
    out['has_current_bowling'] = (out['current_matches_bowled'] > 0).astype(int)
    out['has_roll2_batting'] = out['roll2_strike_rate'].notna().astype(int)
    out['has_roll2_bowling'] = out['roll2_economy_rate'].notna().astype(int)
    out['has_roll3_batting'] = out['roll3_strike_rate'].notna().astype(int)
    out['has_roll3_bowling'] = out['roll3_economy_rate'].notna().astype(int)

    for col in MISSINGNESS_INDICATOR_COLUMNS:
        assert out[col].isna().sum() == 0, f"{col}: indicator must never be null"
        assert set(out[col].unique()).issubset({0, 1}), f"{col}: indicator must only contain 0/1"

    return out
