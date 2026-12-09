"""Deterministic interventions on frozen CF state, independent of relevance labels.

This module does not select test users, fit embeddings, call an API, or truncate
candidate pools. Histories retain their original summation order. Frozen float32
embeddings are promoted to float64 before weighting, accumulation and scoring;
the original RankingTool remains unchanged and is separately audited.
"""
import hashlib
import math

import numpy as np


MASK_SEED = 'coverage-v7-mask-20261107'
DEVELOPMENT_SEED = 'coverage-v7-dev-20261107'
ABSOLUTE_TOLERANCE = 1e-7
RELATIVE_TOLERANCE = 1e-5


def stable_hash(*parts):
    return hashlib.sha256('|'.join(str(x) for x in parts).encode('utf-8')).hexdigest()


def select_mask_groups(tool, history, user_id, domain):
    """Return B's warm item IDs without access to candidates or held-out target."""
    if any(e['user_id'] != user_id or e['domain'] != domain for e in history):
        raise ValueError('Mask history must belong to one user and target domain.')
    warm = {e['item_id'] for e in history if e['item_id'] in tool.index}
    if len(warm) < 2:
        raise ValueError('At least two distinct warm history item groups required.')
    k = min(3, len(warm) // 2)
    return sorted(warm, key=lambda item: (stable_hash(MASK_SEED, user_id, domain, item), item))[:k]


def state_intervention(tool, history, masked_items):
    """Compute full, masked, B and restored states with the SAME denominator.

Every repeated event of a masked item is assigned to B. OOV items contribute
zero but still count toward len(history), exactly as in the existing CF tool.
The empty-mask path is the no-intervention implementation control.
"""
    masked_items = set(masked_items)
    available_warm = {e['item_id'] for e in history if e['item_id'] in tool.index}
    if not masked_items <= available_warm:
        raise ValueError('B must contain only warm item IDs present in history.')
    full = np.zeros(tool.embeddings.shape[1], dtype=np.float64)
    masked = np.zeros_like(full)
    b = np.zeros_like(full)
    a_event_indices, b_event_indices = [], []
    for j, event in enumerate(history):
        item = event['item_id']
        is_b = item in masked_items
        (b_event_indices if is_b else a_event_indices).append(j)
        if item not in tool.index:
            continue
        # Promotion precedes arithmetic; casting only the finished dot is too late.
        contribution = np.asarray(tool.embeddings[tool.index[item]], dtype=np.float64) * float(event['rating']) / 5.0
        full += contribution
        if is_b:
            b += contribution
        else:
            masked += contribution
    denominator = max(1, len(history))
    full /= denominator
    masked /= denominator
    b /= denominator
    restored = masked + b
    return dict(full=full, masked=masked, b=b, restored=restored,
                denominator=denominator, masked_items=sorted(masked_items),
                a_event_indices=a_event_indices, b_event_indices=b_event_indices,
                oov_events=sum(e['item_id'] not in tool.index for e in history))


def candidate_scores(tool, state, candidates):
    if len(candidates) != len(set(candidates)):
        raise ValueError('Duplicate candidates.')
    if any(item not in tool.index for item in candidates):
        raise ValueError('All candidates must be warm.')
    state = np.asarray(state, dtype=np.float64)
    return np.asarray([float(np.asarray(tool.embeddings[tool.index[item]], dtype=np.float64) @ state)
                       for item in candidates], dtype=np.float64)


def rank_items(candidates, scores):
    if len(candidates) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Scores must be finite and aligned with the candidate list.')
    return sorted(candidates, key=lambda item: (-float(scores[candidates.index(item)]), item))


def within_tolerance(actual, expected, atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE):
    actual, expected = np.asarray(actual), np.asarray(expected)
    return bool(np.all(np.abs(actual - expected) <= atol + rtol * np.abs(expected)))


def ndcg_at_10(rank):
    return 1.0 / math.log2(rank + 1) if rank <= 10 else 0.0


def score_kendall_tau_b(first, second):
    """Tau-b on raw scores; exact numerical ties stay ties, not ID-tiebroken."""
    concordant = discordant = only_first_tie = only_second_tie = 0
    for i in range(len(first)):
        for j in range(i):
            a = int(np.sign(first[i] - first[j]))
            b = int(np.sign(second[i] - second[j]))
            if a == 0 and b == 0:
                continue
            if a == 0:
                only_first_tie += 1
            elif b == 0:
                only_second_tie += 1
            elif a == b:
                concordant += 1
            else:
                discordant += 1
    base = concordant + discordant
    den = math.sqrt((base + only_first_tie) * (base + only_second_tie))
    return (concordant - discordant) / den if den else None


def compare_rankings(candidates, first_scores, second_scores, target_id):
    """Report direction consistently as second minus first (masked minus full)."""
    first = rank_items(candidates, first_scores)
    second = rank_items(candidates, second_scores)
    first_rank, second_rank = first.index(target_id) + 1, second.index(target_id) + 1
    intersection = len(set(first[:10]) & set(second[:10]))
    delta = np.asarray(second_scores) - np.asarray(first_scores)
    first_ndcg, second_ndcg = ndcg_at_10(first_rank), ndcg_at_10(second_rank)
    return dict(score_max_absolute_change=float(np.max(np.abs(delta))),
                score_rms_change=float(np.sqrt(np.mean(delta ** 2))),
                score_kendall_tau_b=score_kendall_tau_b(first_scores, second_scores),
                top10_overlap_count=intersection, top10_set_jaccard=intersection / (20 - intersection),
                ordered_top10_equal=first[:10] == second[:10], all_ranks_equal=first == second,
                full_target_rank=first_rank, masked_target_rank=second_rank,
                target_rank_change=second_rank - first_rank,
                full_ndcg_at_10=first_ndcg, masked_ndcg_at_10=second_ndcg,
                ndcg_change=second_ndcg - first_ndcg,
                full_recall_at_10=int(first_rank <= 10), masked_recall_at_10=int(second_rank <= 10),
                recall_change=int(second_rank <= 10) - int(first_rank <= 10),
                full_top10=first[:10], masked_top10=second[:10])
