"""Frozen latent CF and content-only tools with identical interfaces."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

class RankingTool:
    def __init__(self, item_ids, embeddings, kind):
        self.item_ids = list(item_ids)
        self.index = {item: i for i, item in enumerate(item_ids)}
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.kind = kind

    def user_state(self, history):
        state = np.zeros(self.embeddings.shape[1], dtype=np.float32)
        for event in history:
            if event['item_id'] in self.index:
                state += self.embeddings[self.index[event['item_id']]] * float(event['rating']) / 5.0
        return state / max(1, len(history))

    def rank_candidates(self, history, candidates, top_n=None):
        state = self.user_state(history)
        scores = [(item, float(self.embeddings[self.index[item]] @ state)) for item in candidates]
        scores.sort(key=lambda x: (-x[1], x[0]))
        return [{'item_id': item, 'score': score} for item, score in scores[:top_n]]

    def save(self, path):
        np.savez_compressed(path, item_ids=np.array(self.item_ids), embeddings=self.embeddings, kind=self.kind)

    @classmethod
    def load(cls, path):
        values = np.load(path, allow_pickle=False)
        return cls(values['item_ids'].tolist(), values['embeddings'], str(values['kind']))


def fit_cf(events, dimensions=32, seed=2026):
    """Sparse SVD collaborative projection x V V^T; no stored eval-user vectors."""
    users = sorted({e['user_id'] for e in events})
    items = sorted({e['item_id'] for e in events})
    ui, ii = {u: i for i, u in enumerate(users)}, {v: i for i, v in enumerate(items)}
    matrix = sparse.coo_matrix(([float(e['rating']) / 5.0 for e in events],
        ([ui[e['user_id']] for e in events], [ii[e['item_id']] for e in events])),
        shape=(len(users), len(items))).tocsr()
    svd = TruncatedSVD(n_components=min(dimensions, min(matrix.shape) - 1), random_state=seed, n_iter=7)
    svd.fit(matrix)
    tool = RankingTool(items, svd.components_.T, 'cf_svd')
    tool.training_info = {'users': len(users), 'items': len(items), 'events': len(events),
        'dimensions': tool.embeddings.shape[1], 'explained_variance_ratio_sum': float(svd.explained_variance_ratio_.sum()),
        'training_max_timestamp': max(e['timestamp'] for e in events)}
    return tool


def fit_content(item_ids, metadata, dimensions=64, seed=2026):
    """Content TF-IDF/LSA control; no user interaction matrix in fitting."""
    texts = [' '.join(str(metadata[item].get(k, '')) for k in ('title','categories','brand','description')) for item in item_ids]
    matrix = TfidfVectorizer(max_features=12000, sublinear_tf=True, stop_words='english').fit_transform(texts)
    svd = TruncatedSVD(n_components=min(dimensions, min(matrix.shape) - 1), random_state=seed)
    return RankingTool(item_ids, normalize(svd.fit_transform(matrix)), 'content_lsa')
