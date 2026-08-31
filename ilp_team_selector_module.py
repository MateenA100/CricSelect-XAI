"""
Reusable ILP team-selection module for Notebook 15 (and dashboard reuse).

Extracted verbatim from 15_ILP_team_selection.ipynb so a dashboard or other
downstream consumer can import build_and_solve_ilp() (and its supporting
functions) without needing to execute the whole notebook. This module has
no notebook-specific globals - every function takes its inputs as
arguments (pool DataFrame, score column name, constraints dict).
"""
import time

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds

APPROVED_ROLES = ['Batsman', 'Wicketkeeper-Batsman', 'Bowler', 'All-Rounder']
TIER_NAMES_ILP = {'prob_poor': 'Poor', 'prob_average': 'Average', 'prob_elite': 'Elite'}

ILP_CONSTRAINTS = {
    'team_size': 11,
    'role_ranges': {
        'Batsman': [3, 5],
        'Wicketkeeper-Batsman': [1, 2],
        'Bowler': [3, 5],
        'All-Rounder': [1, 3],
    },
    'min_bowling_options': 5,   # Bowlers + All-Rounders
    'min_batting_options': 6,   # Batsman + Wicketkeeper-Batsman + All-Rounder (optional, enabled here)
}


OBJECTIVE_MODES = {
    'A': {'label': 'RF Forecast XI (primary)', 'weights': {'rf': 1.00, 'recent_form': 0.00, 'reliability': 0.00}},
    'B': {'label': 'Balanced Forecast XI (primary)', 'weights': {'rf': 0.70, 'recent_form': 0.20, 'reliability': 0.10}},
    'C': {'label': 'Form XI', 'weights': {'rf': 0.40, 'recent_form': 0.50, 'reliability': 0.10}},
    'D': {'label': 'Reliable XI', 'weights': {'rf': 0.50, 'recent_form': 0.10, 'reliability': 0.40}},
}


def compute_mode_score(df, weights):
    # Score_i = w_rf*RFNormalized + w_form*RecentFormPercentile + w_rel*ReliabilityRatio.
    # Renormalises across (rf, reliability) only when recent_form_percentile is
    # missing - never silently fills a neutral value.
    has_form = df['recent_form_percentile'].notna()
    score = pd.Series(np.nan, index=df.index)
    w = weights

    full_w_sum = w['rf'] + w['recent_form'] + w['reliability']
    score.loc[has_form] = (w['rf'] * df.loc[has_form, 'rf_normalized'] +
                            w['recent_form'] * df.loc[has_form, 'recent_form_percentile'] +
                            w['reliability'] * df.loc[has_form, 'reliability']) / full_w_sum

    if w['recent_form'] > 0:
        renorm_sum = w['rf'] + w['reliability']
        if renorm_sum > 0:
            score.loc[~has_form] = (w['rf'] * df.loc[~has_form, 'rf_normalized'] +
                                     w['reliability'] * df.loc[~has_form, 'reliability']) / renorm_sum
        else:
            score.loc[~has_form] = df.loc[~has_form, 'rf_normalized']  # rf-only fallback of last resort
    else:
        score.loc[~has_form] = (w['rf'] * df.loc[~has_form, 'rf_normalized'] +
                                 w['reliability'] * df.loc[~has_form, 'reliability']) / full_w_sum

    # Only genuinely "renormalised" if this mode actually assigns a nonzero
    # weight to recent_form - otherwise its absence changes nothing.
    renormalized_mask = (~has_form) & (w['recent_form'] > 0)
    return score, renormalized_mask


def check_feasibility(pool_subset, constraints=ILP_CONSTRAINTS):
    issues = []
    n = len(pool_subset)
    if n < constraints['team_size']:
        issues.append(f"Only {n} eligible players available, need {constraints['team_size']}")

    role_counts = pool_subset['role'].value_counts().to_dict()
    for role, (lo, hi) in constraints['role_ranges'].items():
        available = role_counts.get(role, 0)
        if available < lo:
            issues.append(f"Only {available} '{role}' players available, need at least {lo}")

    bowling_available = role_counts.get('Bowler', 0) + role_counts.get('All-Rounder', 0)
    if bowling_available < constraints['min_bowling_options']:
        issues.append(f"Only {bowling_available} bowling options available, need at least {constraints['min_bowling_options']}")

    if constraints.get('min_batting_options'):
        batting_available = (role_counts.get('Batsman', 0) + role_counts.get('Wicketkeeper-Batsman', 0) +
                              role_counts.get('All-Rounder', 0))
        if batting_available < constraints['min_batting_options']:
            issues.append(f"Only {batting_available} batting options available, need at least {constraints['min_batting_options']}")

    min_sum = sum(lo for lo, hi in constraints['role_ranges'].values())
    max_sum = sum(hi for lo, hi in constraints['role_ranges'].values())
    if min_sum > constraints['team_size']:
        issues.append(f"Combined minimum role counts ({min_sum}) exceed team_size ({constraints['team_size']}) - contradictory constraints")
    if max_sum < constraints['team_size']:
        issues.append(f"Combined maximum role counts ({max_sum}) cannot reach team_size ({constraints['team_size']}) - contradictory constraints")

    return {'feasible': len(issues) == 0, 'issues': issues, 'n_candidates': n, 'role_counts': role_counts}


def build_and_solve_ilp(pool_subset, score_col, constraints=ILP_CONSTRAINTS, cross_league=False):
    """Builds and solves one ILP instance. pool_subset must already be
    filtered to the eligible candidates for this specific league/season
    (or all five leagues, for the cross-league scenario)."""
    pool_subset = pool_subset.reset_index(drop=True)
    n = len(pool_subset)
    if n == 0:
        return {'status': 'Infeasible', 'reason': 'No eligible candidates in this pool', 'n_candidates': 0}

    scores = pool_subset[score_col].fillna(0).values  # never pass NaN to the solver
    c = -scores  # scipy.milp minimises, so negate to maximise

    role_masks = {role: (pool_subset['role'] == role).values.astype(float) for role in APPROVED_ROLES}

    A_rows, lb_rows, ub_rows, row_labels = [], [], [], []
    A_rows.append(np.ones(n)); lb_rows.append(constraints['team_size']); ub_rows.append(constraints['team_size'])
    row_labels.append('team_size')
    for role, (lo, hi) in constraints['role_ranges'].items():
        A_rows.append(role_masks[role]); lb_rows.append(lo); ub_rows.append(hi)
        row_labels.append(f'role_{role}')

    bowling_mask = role_masks['Bowler'] + role_masks['All-Rounder']
    A_rows.append(bowling_mask); lb_rows.append(constraints['min_bowling_options']); ub_rows.append(n)
    row_labels.append('min_bowling_options')

    if constraints.get('min_batting_options'):
        batting_mask = role_masks['Batsman'] + role_masks['Wicketkeeper-Batsman'] + role_masks['All-Rounder']
        A_rows.append(batting_mask); lb_rows.append(constraints['min_batting_options']); ub_rows.append(n)
        row_labels.append('min_batting_options')

    n_cross_league_constraints = 0
    if cross_league:
        for player, idx in pool_subset.groupby('player_name').groups.items():
            positions = list(idx)
            if len(positions) > 1:
                mask = np.zeros(n)
                mask[positions] = 1
                A_rows.append(mask); lb_rows.append(0); ub_rows.append(1)
                row_labels.append(f'cross_league_dedup_{player}')
                n_cross_league_constraints += 1

    constraint_matrix = np.array(A_rows)
    lin_constraint = LinearConstraint(constraint_matrix, lb=np.array(lb_rows, dtype=float), ub=np.array(ub_rows, dtype=float))
    bounds = Bounds(lb=0, ub=1)
    integrality = np.ones(n)

    t0 = time.time()
    result = milp(c=c, constraints=lin_constraint, bounds=bounds, integrality=integrality)
    runtime = time.time() - t0

    if not result.success:
        return {'status': 'Infeasible', 'reason': result.message, 'runtime_seconds': runtime, 'n_candidates': n}

    selected_mask = result.x > 0.5
    selected = pool_subset.loc[selected_mask].copy()

    return {
        'status': 'Optimal', 'objective_value': float(-result.fun),
        'selected_players': selected,
        'role_counts': selected['role'].value_counts().to_dict(),
        'league_counts': selected['league'].value_counts().to_dict(),
        'bowling_options': int(selected['role'].isin(['Bowler', 'All-Rounder']).sum()),
        'batting_options': int(selected['role'].isin(['Batsman', 'Wicketkeeper-Batsman', 'All-Rounder']).sum()),
        'rf_coverage': int(selected['rf_prediction_available'].sum()) if 'rf_prediction_available' in selected.columns else None,
        'runtime_seconds': runtime, 'n_candidates': n,
        'n_cross_league_constraints_added': n_cross_league_constraints,
        'solver': 'scipy.optimize.milp (HiGHS)', 'solver_version': scipy.__version__,
    }


def _predicted_tier(row):
    probs = {'Poor': row['prob_poor'], 'Average': row['prob_average'], 'Elite': row['prob_elite']}
    return max(probs, key=probs.get), probs


def generate_selection_explanations(pool_subset, result, constraints=ILP_CONSTRAINTS, score_col='score_mode_A'):
    selected = result['selected_players']
    role_counts = result['role_counts']
    explanations = []

    for _, row in selected.iterrows():
        predicted_tier, probs = _predicted_tier(row)
        reasons = []
        if probs['Elite'] >= 0.5:
            reasons.append(f"a high Elite probability ({probs['Elite']:.0%})")
        elif probs['Average'] + probs['Elite'] >= 0.6:
            reasons.append(f"a solid predicted performance ({predicted_tier} most likely, {probs[predicted_tier]:.0%})")
        if pd.notna(row['recent_form_percentile']) and row['recent_form_percentile'] >= 0.70:
            reasons.append(f"strong recent form (top {max(1, round(100 * (1 - row['recent_form_percentile']))):.0f}% of peers)")
        if row['reliability'] >= 0.70:
            reasons.append("high reliability/experience")
        if row['role'] == 'Wicketkeeper-Batsman':
            reasons.append("fulfils the wicketkeeper-batter requirement")
        if row['role'] in ('Bowler', 'All-Rounder') and result['bowling_options'] <= constraints['min_bowling_options'] + 1:
            reasons.append("needed to satisfy the minimum bowling-options requirement")
        reason_text = (f"Selected as a {row['role'].lower()} because of " + ", ".join(reasons) + "."
                        if reasons else f"Selected as a {row['role'].lower()} based on overall selection score "
                                        f"({row[score_col]:.3f}).")

        explanations.append({
            'player_name': row['player_name'], 'league': row['league'], 'role': row['role'],
            'predicted_tier': predicted_tier, 'prob_poor': probs['Poor'], 'prob_average': probs['Average'],
            'prob_elite': probs['Elite'], 'rf_expected_score': row['rf_expected_score'],
            'recent_form_percentile': row['recent_form_percentile'], 'reliability': row['reliability'],
            'reliability_percentile': row['reliability_percentile'],
            'final_objective_contribution': row[score_col], 'reason_for_selection': reason_text,
        })
    return pd.DataFrame(explanations)


def explain_strong_exclusions(pool_subset, result, score_col='score_mode_A', top_n_per_role=2):
    selected_keys = set(zip(result['selected_players']['player_name'], result['selected_players']['league']))
    excluded = pool_subset[~pool_subset.apply(lambda r: (r['player_name'], r['league']) in selected_keys, axis=1)]
    role_counts = result['role_counts']
    exclusion_rows = []
    for role in APPROVED_ROLES:
        role_excluded = excluded[excluded['role'] == role].sort_values(score_col, ascending=False).head(top_n_per_role)
        role_max = ILP_CONSTRAINTS['role_ranges'][role][1]
        at_max = role_counts.get(role, 0) >= role_max
        for _, row in role_excluded.iterrows():
            if at_max:
                reason = (f"High forecast score ({row[score_col]:.3f}), but excluded because the maximum number "
                          f"of {role.lower()}s ({role_max}) had already been reached.")
            else:
                reason = (f"High forecast score ({row[score_col]:.3f}), but a higher-scoring combination of "
                          f"players filled the remaining team-size limit first.")
            exclusion_rows.append({'player_name': row['player_name'], 'league': row['league'], 'role': row['role'],
                                    'score': row[score_col], 'reason_for_exclusion': reason})
    return pd.DataFrame(exclusion_rows)
