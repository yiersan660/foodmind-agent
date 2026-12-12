"""检索测试：python -m agent.tests.test_retrieval（不需要向量模型；向量部分用假模型测流程）"""
from ..retrieval import BM25, clean_query, clean_query2, name_substring_search, SearchEngine
from ..dense import Dense, Hybrid, rrf


def main():
    recs = [{"id": "a", "name": "红烧排骨", "ingredients": [{"name": "排骨"}, {"name": "冰糖"}]},
            {"id": "b", "name": "糖醋排骨", "ingredients": [{"name": "排骨"}, {"name": "醋"}]},
            {"id": "c", "name": "番茄炒蛋", "ingredients": [{"name": "番茄"}, {"name": "鸡蛋"}]},
            {"id": "d", "name": "麻辣牛蛙", "ingredients": [{"name": "牛蛙"}, {"name": "辣椒"}]}]
    bm = BM25(recs)
    assert clean_query("红烧排骨怎么做？") .strip() == "红烧排骨"
    assert bm.search("红烧排骨怎么做", 1)[0][0] == "a"
    assert bm.search("排骨红烧怎么做", 1)[0][0] == "a"             # 说法调换也能找到
    assert bm.search("西红柿炒鸡蛋", 1)[0][0] == "c"                # 西红柿 -> 番茄（同义词归一）
    assert name_substring_search({r["id"]: r for r in recs}, "排骨红烧怎么做") == []   # 对照组做不到
    assert [x for x, _ in rrf([("x", 9), ("y", 1)], [("y", 9), ("z", 1)], k=3)] == ["y", "x", "z"]
    import numpy as np
    def fake(texts, batch=1):
        E = np.array([[t.count("蛙"), t.count("排骨"), t.count("番茄"), 1e-3] for t in texts], float)
        return E / np.linalg.norm(E, axis=1, keepdims=True)
    h = Hybrid(bm, Dense(recs, encoder=fake))
    assert h.search("牛蛙", 1)[0][0] == "d"
    # 引擎：清洗 / 错字 / 精确菜名通道
    assert clean_query2("紅燒排骨咋整啊😂") == "红烧排骨" and clean_query2("哈密瓜怎么切呀") == "哈密瓜怎么切"   # 句尾语气词删，“哈密瓜”不动
    many = recs + [{"id": f"x{i}", "name": f"红烧排骨{i}号", "ingredients": [{"name": "排骨"}]} for i in range(30)] \
                + [{"id": "e", "name": "肉煎饼", "ingredients": [{"name": "肉"}]}, {"id": "f", "name": "茄子肉煎饼", "ingredients": [{"name": "茄子"}]}]
    eng = SearchEngine(many, BM25(many), None)
    assert eng.prepare("红烧排谷怎么做") == "红烧排骨"                               # 同音错字纠正（“排骨”是常见菜名用字）
    assert eng.search("老婆生日，想做个红烧排骨，求个靠谱做法", 1)[0][0] == "a"        # 长句里的独立菜名 -> 精确通道
    assert eng.last["exact"]
    eng.search("肉煎饼茄子怎么做", 3)
    assert not eng.last["exact"]                                                   # 菜名和别的词连在一起：不强行精确匹配
    print("检索测试通过 12/12")


if __name__ == "__main__":
    main()
