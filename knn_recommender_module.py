"""
Standalone, importable module for the KNNPlayerRecommender class.

This class must live in a real .py file (not be defined inline in a
notebook cell) so that joblib/pickle can serialize and later reload it -
pickle requires a class to be importable by its module path. This also
makes the class directly importable by a future frontend/backend service
without needing to re-run the notebook.
"""
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances, manhattan_distances, cosine_distances


class KNNPlayerRecommender:
    LOW_CONFIDENCE_SIMILARITY_THRESHOLD = 50.0  # Correction Step 8

    def __init__(self, role_features, role_scalers, role_populations, role_keys, role_scaled_features,
                 metric, reference_distributions, group_reference_distributions, feature_groups,
                 display_explanation_features, favourable_if_higher, similarity_category_thresholds,
                 role_population_map, broad_archetype_lookup, role_style_lookup, rf_lookup,
                 replacement_weights, player_master):
        self.role_features = role_features
        self.role_scalers = role_scalers
        self.role_populations = role_populations
        self.role_keys = role_keys
        self.role_scaled_features = role_scaled_features
        self.metric = metric
        self.reference_distributions = reference_distributions
        self.group_reference_distributions = group_reference_distributions
        self.feature_groups = feature_groups
        self.display_explanation_features = display_explanation_features
        self.favourable_if_higher = favourable_if_higher
        self.similarity_category_thresholds = similarity_category_thresholds
        self.role_population_map = role_population_map
        self.broad_archetype_lookup = broad_archetype_lookup
        self.role_style_lookup = role_style_lookup
        self.rf_lookup = rf_lookup
        self.replacement_weights = replacement_weights
        self.player_master = player_master
        self._dist_fns = {'euclidean': euclidean_distances, 'manhattan': manhattan_distances, 'cosine': cosine_distances}

    def resolve_player(self, player_name, league=None):
        matches = self.player_master[self.player_master['player_name'] == player_name]
        if matches.empty:
            return {'status': 'not_found', 'message': "No player named '" + player_name + "' found."}
        if league is not None:
            exact = matches[matches['league'] == league]
            if exact.empty:
                return {'status': 'not_found',
                        'message': "'" + player_name + "' not found in league '" + league + "'.",
                        'available_leagues': sorted(matches['league'].unique())}
            return {'status': 'ok', 'row': exact.iloc[0]}
        if len(matches) > 1:
            return {'status': 'ambiguous', 'message': "'" + player_name + "' appears in multiple leagues.",
                    'available_leagues': sorted(matches['league'].unique())}
        return {'status': 'ok', 'row': matches.iloc[0]}

    def _categorize(self, sd):
        for label, threshold in self.similarity_category_thresholds:
            if sd <= threshold:
                return label
        return 'Different'

    def similarity_score(self, distance, pop_name):
        ref = self.reference_distributions[pop_name]
        frac = np.searchsorted(ref, distance, side='right') / len(ref)
        return round(100 * (1 - frac), 1)

    def feature_breakdown(self, query_key, candidate_key, pop_name):
        feats = self.role_features[pop_name]
        keys = self.role_keys[pop_name]
        q_pos, c_pos = keys.index(query_key), keys.index(candidate_key)
        raw_q = self.role_populations[pop_name][feats].iloc[q_pos]
        raw_c = self.role_populations[pop_name][feats].iloc[c_pos]
        z_q = self.role_scaled_features[pop_name][q_pos]
        z_c = self.role_scaled_features[pop_name][c_pos]
        sq_diffs = (z_q - z_c) ** 2
        total = sq_diffs.sum()
        out = []
        for i, feat in enumerate(feats):
            sd = abs(z_q[i] - z_c[i])
            contribution = float(sq_diffs[i] / total) if total > 0 else 0.0
            out.append({'feature': feat, 'query_value': float(raw_q[feat]), 'candidate_value': float(raw_c[feat]),
                        'absolute_difference': float(abs(raw_q[feat] - raw_c[feat])),
                        'standardised_difference': float(sd), 'distance_contribution': contribution,
                        'similarity_category': self._categorize(sd)})
        return out

    def why_similar(self, breakdown, pop_name, n=4):
        display_feats = set(self.display_explanation_features[pop_name])
        relevant = sorted([row for row in breakdown if row['feature'] in display_feats],
                           key=lambda r: r['standardised_difference'])[:n]
        if not relevant:
            return "No directly comparable role-relevant features were found."
        phrases = [r['feature'].replace('_', ' ') for r in relevant]
        joined = phrases[0] if len(phrases) == 1 else ', '.join(phrases[:-1]) + ' and ' + phrases[-1]
        return "Similar because both players have close " + joined + "."

    def trade_offs(self, breakdown, pop_name, candidate_name, n=2):
        display_feats = set(self.display_explanation_features[pop_name])
        relevant = sorted([row for row in breakdown if row['feature'] in display_feats],
                           key=lambda r: -r['standardised_difference'])[:n]
        parts = []
        for row in relevant:
            higher_fav = self.favourable_if_higher.get(row['feature'], True)
            cand_higher = row['candidate_value'] > row['query_value']
            direction = 'higher' if cand_higher else 'lower'
            note = 'generally favourable' if (cand_higher == higher_fav) else 'generally less favourable'
            parts.append(candidate_name + " has a " + direction + " " + row['feature'].replace('_', ' ') +
                         " (%.2f vs %.2f, %s)" % (row['candidate_value'], row['query_value'], note))
        if not parts:
            return "No notable trade-offs among the role-relevant features."
        return ("Main trade-off: " + "; ".join(parts) + ". (KNN identifies similarity - it does not judge "
                "which player is objectively better; a difference is not automatically negative.)")

    def group_similarities(self, query_key, candidate_key, pop_name):
        feats = self.role_features[pop_name]
        keys = self.role_keys[pop_name]
        q_pos, c_pos = keys.index(query_key), keys.index(candidate_key)
        scaled = self.role_scaled_features[pop_name]
        dist_fn = self._dist_fns[self.metric]
        scores = {}
        for group_name, group_feats in self.feature_groups[pop_name].items():
            sub_idx = [feats.index(f) for f in group_feats]
            q_sub, c_sub = scaled[q_pos][sub_idx].reshape(1, -1), scaled[c_pos][sub_idx].reshape(1, -1)
            sub_dist = dist_fn(q_sub, c_sub).ravel()[0]
            ref = self.group_reference_distributions[(pop_name, group_name)]
            frac = np.searchsorted(ref, sub_dist, side='right') / len(ref)
            scores[group_name] = round(100 * (1 - frac), 1)
        full_dist = dist_fn(scaled[q_pos].reshape(1, -1), scaled[c_pos].reshape(1, -1)).ravel()[0]
        scores['overall_similarity'] = self.similarity_score(full_dist, pop_name)
        return scores

    def kmeans_info(self, player_name, league):
        key = (player_name, league)
        return {'broad_archetype': self.broad_archetype_lookup.get(key, 'Unknown'),
                'role_specific_style': self.role_style_lookup.get(key, 'Unknown')}

    def rf_info(self, player_name, league):
        key = (player_name, league)
        if key not in self.rf_lookup.index:
            return {'available': False, 'label': '2024 holdout prediction', 'message': 'Prediction unavailable'}
        row = self.rf_lookup.loc[key]
        probs = {'Poor': row['prob_poor'], 'Average': row['prob_average'], 'Elite': row['prob_elite']}
        return {'available': True, 'label': '2024 holdout prediction', 'predicted_tier': row['rf_2024_tier_label'],
                'probabilities': probs, 'confidence': max(probs.values()), 'ranking_score': row['ranking_score']}

    def recommend(self, player_name, league=None, top_k=5, same_role=True, same_league=False, cross_league=True,
                  minimum_reliability=None, style_match=False, exclude_same_player_other_leagues=True):
        resolved = self.resolve_player(player_name, league)
        if resolved['status'] != 'ok':
            return resolved
        q_row = resolved['row']
        q_name, q_league, q_role = q_row['player_name'], q_row['league'], q_row['role']
        pop_name = self.role_population_map[q_role]
        pop_df = self.role_populations[pop_name]
        keys = self.role_keys[pop_name]
        scaled = self.role_scaled_features[pop_name]
        q_key = (q_name, q_league)
        q_pos = keys.index(q_key)
        q_vec = scaled[q_pos].reshape(1, -1)

        mask = np.ones(len(pop_df), dtype=bool)
        if exclude_same_player_other_leagues:
            mask &= (pop_df['player_name'].values != q_name)
        else:
            mask &= ~((pop_df['player_name'].values == q_name) & (pop_df['league'].values == q_league))
        if same_role:
            mask &= (pop_df['role'].values == q_role)
        if same_league:
            mask &= (pop_df['league'].values == q_league)
        elif not cross_league:
            mask &= (pop_df['league'].values == q_league)
        if minimum_reliability is not None:
            mask &= (pop_df['reliability_weight'].values >= minimum_reliability)
        if style_match:
            q_style = self.role_style_lookup.get(q_key)
            cand_styles = pop_df.apply(lambda r: self.role_style_lookup.get((r['player_name'], r['league'])), axis=1)
            mask &= (cand_styles.values == q_style)

        n_eligible = int(mask.sum())
        if n_eligible == 0:
            return {'status': 'insufficient_candidates', 'query': {'player_name': q_name, 'league': q_league, 'role': q_role},
                    'recommendations': [], 'n_eligible_candidates': 0,
                    'warning': 'No valid candidates found matching the requested filters.'}

        positions = np.where(mask)[0]
        cand_vecs = scaled[positions]
        distances = self._dist_fns[self.metric](q_vec, cand_vecs).ravel()
        order = np.argsort(distances)
        n_return = min(top_k, n_eligible)
        chosen = positions[order[:n_return]]
        chosen_dist = distances[order[:n_return]]

        recs = []
        for pos, dist in zip(chosen, chosen_dist):
            row = pop_df.iloc[pos]
            recs.append({'player_name': row['player_name'], 'league': row['league'], 'role': row['role'],
                         'raw_distance': float(dist)})
        warning = None if n_return == top_k else ("Only " + str(n_return) + " valid candidate(s) available.")

        # Correction Step 8: low-confidence warning - do not present every
        # result as an equally strong recommendation.
        low_confidence_warning = None
        if recs:
            top_similarity = self.similarity_score(recs[0]['raw_distance'], pop_name)
            if top_similarity < self.LOW_CONFIDENCE_SIMILARITY_THRESHOLD:
                low_confidence_warning = "No highly similar player was found under the selected filters."

        return {'status': 'ok', 'query': {'player_name': q_name, 'league': q_league, 'role': q_role},
                'metric': self.metric, 'role_population': pop_name, 'recommendations': recs,
                'n_eligible_candidates': n_eligible, 'warning': warning,
                'low_confidence_warning': low_confidence_warning}

    def recommend_with_hybrid_rerank(self, player_name, league=None, top_k=5, over_fetch_factor=3, **kwargs):
        """Optional HYBRID mode - NOT pure KNN similarity. Over-fetches from
        .recommend(), then re-ranks by a labelled replacement score:
        similarity + RF ranking + reliability. When a candidate lacks an RF
        prediction, the RF weight is NOT replaced with similarity again -
        the remaining (similarity, reliability) weights are renormalised to
        sum to 1 instead (Correction Step 7)."""
        base = self.recommend(player_name, league=league, top_k=top_k * over_fetch_factor, **kwargs)
        if base['status'] != 'ok':
            return base
        w = self.replacement_weights
        w_sim_only = w['similarity'] / (w['similarity'] + w['reliability'])
        w_rel_only = w['reliability'] / (w['similarity'] + w['reliability'])
        for r in base['recommendations']:
            sim = self.similarity_score(r['raw_distance'], base['role_population']) / 100
            rf_info = self.rf_info(r['player_name'], r['league'])
            reliability = self.role_populations[base['role_population']].loc[
                (self.role_populations[base['role_population']]['player_name'] == r['player_name']) &
                (self.role_populations[base['role_population']]['league'] == r['league']), 'reliability_weight'].iloc[0]
            r['similarity_component'] = sim
            r['reliability_component'] = reliability
            if rf_info['available']:
                rf_component = rf_info['ranking_score'] / 2
                r['rf_ranking_component'] = rf_component
                r['weights_used'] = dict(w)
                r['replacement_score'] = w['similarity'] * sim + w['rf_ranking'] * rf_component + w['reliability'] * reliability
            else:
                r['rf_ranking_component'] = None
                r['weights_used'] = {'similarity': w_sim_only, 'rf_ranking': 0.0, 'reliability': w_rel_only}
                r['replacement_score'] = w_sim_only * sim + w_rel_only * reliability
        base['recommendations'] = sorted(base['recommendations'], key=lambda r: -r['replacement_score'])[:top_k]
        base['label'] = 'HYBRID replacement reranking - NOT pure KNN similarity'
        return base
