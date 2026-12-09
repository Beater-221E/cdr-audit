"""Label-free content/CF baselines for frozen evidence-complement experiments.

No model loading, training, network access, or outcome-dependent selection.
Defaults (RRF60, recency half-life180 days, MMR lambda.5) are prespecified.
Selectors budget unique item groups; selecting a group retains all its events.
"""
from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np

MATCHED_KIND = 'matched_title90_category50'

def item_text(meta):
    title = ' '.join(str(meta.get('title', '')).split())[:90]
    cats = meta.get('categories', [])
    while cats and isinstance(cats[0], list): cats = cats[0]
    category = '/'.join(str(c) for c in cats[-2:])[:50] if isinstance(cats, list) else str(cats)[:50]
    return f'{title} [{category}]'

def unit_rows(vectors):
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all(): raise ValueError('Expected finite 2D vectors with nonzero dimension')
    scale = np.max(np.abs(x), axis=1, keepdims=True)
    scaled = np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    return np.divide(scaled, norms, out=np.zeros_like(x), where=norms > 0)

@dataclass
class EmbeddingTable:
    item_ids: Sequence[str]
    vectors: np.ndarray
    provenance: Mapping

    def __post_init__(self):
        required = ('input_kind', 'fields', 'renderer', 'encoder_id', 'encoder_revision', 'inputs_sha256')
        if any(k not in self.provenance for k in required): raise ValueError('Embedding provenance missing required fields')
        if self.provenance['input_kind'] == MATCHED_KIND:
            if list(self.provenance['fields']) != ['title', 'categories']: raise ValueError('Matched inputs require title/categories only')
            if any(not self.provenance.get(k) or str(self.provenance.get(k)).lower() == 'unknown' for k in ('renderer', 'encoder_id', 'encoder_revision', 'inputs_sha256', 'rendered_visible_texts_sha256')):
                raise ValueError('Matched embeddings require identified encoder and exact rendered-input hash')
            if self.provenance.get('item_key_visible_texts_compatible') is not True:
                raise ValueError('Per-item table requires verified identical visible metadata for every occurrence; otherwise build per-event text-key adapter')
        self.item_ids = list(self.item_ids)
        if len(self.item_ids) != len(set(self.item_ids)): raise ValueError('Duplicate embedding item IDs')
        self.vectors = unit_rows(self.vectors)
        if self.vectors.shape[0] != len(self.item_ids): raise ValueError('Embedding IDs/rows mismatch')
        self.index = {item:i for i,item in enumerate(self.item_ids)}

    def require_matched(self):
        if self.provenance['input_kind'] != MATCHED_KIND: raise ValueError('Richer/unknown text is not a matched-information baseline')


def validate_history(history, query_timestamp):
    if not np.isfinite(query_timestamp): raise ValueError('Finite query timestamp required')
    for e in history:
        if not np.isfinite(e['timestamp']) or e['timestamp'] >= query_timestamp: raise ValueError('History must be strictly pre-query, including OOV events')
        r = float(e.get('rating', 5.))
        if not np.isfinite(r) or not 0 <= r <= 5: raise ValueError('Expected rating in [0,5]')


def _candidates(candidates, index):
    if len(candidates) != len(set(candidates)): raise ValueError('Duplicate candidates')
    if any(i not in index for i in candidates): raise ValueError('Candidate embedding missing; never silently drop candidates')
    return np.array([index[i] for i in candidates], dtype=np.int64)


def rank_scores(scores):
    if not all(np.isfinite(v) for v in scores.values()): raise ValueError('Nonfinite score')
    return sorted(scores, key=lambda i:(-scores[i], i))


def _history_coverage(table, history, allow_missing_history, coverage):
    missing = [e['item_id'] for e in history if e['item_id'] not in table.index]
    if missing and not allow_missing_history:
        raise ValueError('Every supplied history item must have an embedding for matched-information comparisons')
    if allow_missing_history and coverage is None:
        raise ValueError('Explicit missing-history opt-in requires a mutable coverage record')
    if coverage is not None:
        coverage.update(history_events=len(history), covered_history_events=len(history)-len(missing),
            missing_history_events=len(missing), missing_history_item_ids=sorted(set(missing)),
            zero_vector_history_events=sum(not np.any(table.vectors[table.index[e['item_id']]]) for e in history if e['item_id'] in table.index),
            allow_missing_history=allow_missing_history)


def content_scores(table, history, candidates, query_timestamp, *, require_matched=True, allow_missing_history=False, coverage=None):
    if require_matched: table.require_matched()
    validate_history(history, query_timestamp); ix = _candidates(candidates, table.index)
    _history_coverage(table, history, allow_missing_history, coverage)
    centroid = np.zeros(table.vectors.shape[1], dtype=np.float64)
    for e in history:
        if e['item_id'] in table.index: centroid += table.vectors[table.index[e['item_id']]] * float(e.get('rating',5.))/5.
    norm = np.linalg.norm(centroid)
    if norm > 0: centroid /= norm
    return dict(zip(candidates, map(float, table.vectors[ix] @ centroid)))


def recency_cf_scores(tool, history, candidates, query_timestamp, *, half_life_days=180., normalization_count=None):
    validate_history(history, query_timestamp)
    if not np.isfinite(half_life_days) or half_life_days <= 0: raise ValueError('Positive half life required')
    n = len(history) if normalization_count is None else normalization_count
    if not isinstance(n, (int, np.integer)) or n < len(history): raise ValueError('Denominator must be an integer at least the supplied history length; use original full-history count for A/B states')
    ix = _candidates(candidates, tool.index)
    emb = np.asarray(tool.embeddings, dtype=np.float64); state = np.zeros(emb.shape[1], dtype=np.float64)
    for e in history:
        if e['item_id'] in tool.index:
            w = float(e.get('rating',5.))/5. * 2.**(-(query_timestamp-e['timestamp'])/(86400.*half_life_days))
            state += emb[tool.index[e['item_id']]] * w
    scores = emb[ix] @ (state/max(1,n))
    if not np.isfinite(scores).all(): raise ValueError('Nonfinite CF input or state')
    return dict(zip(candidates, map(float, scores)))


def rrf_fusion(score_maps, *, k=60.):
    """Equal-weight RRF; average tied ranks; constant/OOV score maps contribute zero."""
    if not np.isfinite(k) or k <= 0: raise ValueError('Positive RRF k required')
    if not score_maps: return {}
    ids = set(score_maps[0]); out = {i:0. for i in sorted(ids)}
    for scores in score_maps:
        if set(scores) != ids: raise ValueError('RRF inputs must have identical candidate sets')
        ordered = rank_scores(scores)
        if not ordered or len(set(scores.values())) == 1: continue
        start = 0
        while start < len(ordered):
            end = start+1
            while end < len(ordered) and scores[ordered[end]] == scores[ordered[start]]: end += 1
            tied_rank = (start+1+end)/2.
            for item in ordered[start:end]: out[item] += 1./(k+tied_rank)
            start = end
    return out


def _selector_inputs(table, history, candidates, query_timestamp, k, allow_missing_history=False, coverage=None):
    table.require_matched(); validate_history(history, query_timestamp)
    _history_coverage(table, history, allow_missing_history, coverage)
    if not isinstance(k, int) or k < 0: raise ValueError('k must be nonnegative integer item-group count')
    ci = _candidates(candidates, table.index)
    latest = {}
    for e in history:
        if e['item_id'] in table.index: latest[e['item_id']] = max(latest.get(e['item_id'], -np.inf), e['timestamp'])
    ids = sorted(latest)
    if not ids or not len(ci) or k == 0: return [], np.empty((0, table.vectors.shape[1])), {}, latest
    v = table.vectors[[table.index[i] for i in ids]]
    # Entire visible candidate set only; no target identifier or outcomes accepted.
    relevance = np.clip((v @ table.vectors[ci].T).max(axis=1), 0., 1.)
    return ids, v, dict(zip(ids, map(float, relevance))), latest


def select_relevant_items(table, history, candidates, query_timestamp, k, *, allow_missing_history=False, coverage=None):
    ids, _, rel, latest = _selector_inputs(table, history, candidates, query_timestamp, k, allow_missing_history, coverage)
    return sorted(ids, key=lambda i:(-rel[i], -latest[i], i))[:k]


def select_mmr_items(table, history, candidates, query_timestamp, k, *, relevance_weight=.5, allow_missing_history=False, coverage=None):
    if not 0 <= relevance_weight <= 1: raise ValueError('MMR relevance_weight must lie in [0,1]')
    ids, v, rel, latest = _selector_inputs(table, history, candidates, query_timestamp, k, allow_missing_history, coverage)
    index = {i:j for j,i in enumerate(ids)}; selected = []
    while len(selected) < min(k,len(ids)):
        utility = {}
        for item in ids:
            if item in selected: continue
            redundancy = max(0., max((float(v[index[item]] @ v[index[j]]) for j in selected), default=0.))
            utility[item] = relevance_weight*rel[item]-(1-relevance_weight)*redundancy
        selected.append(min(utility,key=lambda i:(-utility[i],-latest[i],i)))
    return selected


def selected_events(history, item_ids):
    """Preserve original event order and every occurrence of selected item groups."""
    wanted = set(item_ids)
    if not wanted <= {e['item_id'] for e in history}: raise ValueError('Selected item absent from history')
    return [e for e in history if e['item_id'] in wanted]
