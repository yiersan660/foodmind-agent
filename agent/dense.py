"""F1 向量检索 + RRF 融合。
向量检索原理：用一个中文向量模型（bge-small-zh）把“查询”和“每道菜”都变成 512 维向量，意思相近的文本向量方向相近；
用余弦相似度（单位向量的点积）排序。它能把“蛙肉滑嫩的川菜”和“麻辣牛蛙”联系起来，BM25 只能按字面匹配做不到。
RRF（倒数排名融合）：两路检索各自排好序，每道菜的融合分 = Σ 1/(60 + 它在每一路里的名次)。
只看名次不看原始分数，所以不用把 BM25 分数和余弦相似度调到同一个尺度，简单又稳。

需要：pip install sentence-transformers（会自动装 PyTorch）；第一次运行会下载模型（约 100MB）。
向量会缓存到 data/processed/emb_<模型名>.npy，之后不用重算。"""
import json
from pathlib import Path
from .retrieval import doc_text, clean_query

MODEL = "BAAI/bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："     # bge 系列对“查询”建议加的前缀（文档不加）


class Dense:
    def __init__(self, recs, cache_dir="data/processed", model=MODEL, encoder=None, batch=256):
        import numpy as np
        self.np = np
        self.ids = [r["id"] for r in recs]
        self.enc = encoder or self._load(model)
        cache = Path(cache_dir) / f"emb_{model.split('/')[-1]}.npy"
        meta = cache.with_suffix(".ids.json")
        old = json.loads(meta.read_text(encoding="utf-8")) if encoder is None and cache.exists() and meta.exists() else None
        if old == self.ids:
            self.E = np.load(cache)
        elif old and set(old) <= set(self.ids):                     # 知识库只是新增了菜谱（如精选整合版）：只算新增的，不重算 3.9 万道
            E0, pos = np.load(cache), {i: j for j, i in enumerate(old)}
            new = [r for r in recs if r["id"] not in pos]
            En = self.enc([doc_text(r) for r in new], batch) if new else np.zeros((0, E0.shape[1]), dtype=E0.dtype)
            posn = {r["id"]: j for j, r in enumerate(new)}
            self.E = np.stack([E0[pos[i]] if i in pos else En[posn[i]] for i in self.ids])
        else:
            texts = [doc_text(r) for r in recs]
            self.E = self.enc(texts, batch)
            if encoder is None:
                np.save(cache, self.E)
                meta.write_text(json.dumps(self.ids), encoding="utf-8")

    @staticmethod
    def _load(model):
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(model)
        def enc(texts, batch=256):
            return m.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=len(texts) > 1000)
        return enc

    def search(self, query, k=10):
        q = self.enc([QUERY_PREFIX + clean_query(query)], 1)[0]
        s = self.E @ q
        top = self.np.argsort(-s)[:k]
        return [(self.ids[j], float(s[j])) for j in top]


def rrf(*ranked_lists, k=10, c=60, weights=None):
    """（加权）倒数排名融合：每路结果 [(id, 分数)...]，融合分 = Σ 权重 × 1/(c + 名次)。
    等权时，一路明显更弱（如描述类查询上的 BM25）会把错误结果混进来；所以允许给强的一路更高权重。"""
    weights = weights or [1.0] * len(ranked_lists)
    acc = {}
    for w, lst in zip(weights, ranked_lists):
        for rank, (rid, _) in enumerate(lst):
            acc[rid] = acc.get(rid, 0.0) + w / (c + rank + 1)
    return sorted(acc.items(), key=lambda x: -x[1])[:k]


class Hybrid:
    """BM25 + 向量，各取前 50，用（加权）RRF 融合。w_dense = 向量一路相对 BM25 的权重。"""
    def __init__(self, bm25, dense, depth=50, w_dense=1.0):
        self.bm25, self.dense, self.depth, self.w_dense = bm25, dense, depth, w_dense

    def search(self, query, k=10):
        return rrf(self.bm25.search(query, self.depth), self.dense.search(query, self.depth), k=k,
                   weights=[1.0, self.w_dense])
