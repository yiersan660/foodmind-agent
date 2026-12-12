"""输入理解小模型（定稿方案第 3 步）：一个小中文编码器（默认 hfl/rbt3，3 层、约 3800 万参数），同时判
  整句：意图（改 / 问 / 其它）、要不要完整做法、口味（没说 / 喜欢辣 / 少辣 / 不辣）、过敏 9 类、忌口 4 类
  每个食材（句子里用【】标出来）：态度（有 / 没有 / 不要 / 问到 / 菜名）
认食材还是靠词表（state.find_terms），模型只判“意思”。全程 CPU（不碰 NVIDIA 显卡）。
  & D:\\venvs\\ft\\Scripts\\python.exe -m agent.nlu_model train --smoke       试跑：200 条、1 轮，看能不能跑通、估时间
  & D:\\venvs\\ft\\Scripts\\python.exe -m agent.nlu_model train               正式训练 → models/nlu_v1/
训练数据：python -m agent.nlu_data（data/nlu_train/train_v1.jsonl、val_v1.jsonl）。
用法：state.py 里 FM_NLU=models/nlu_v1 时开启（规则 + 模型：模型有把握用模型，否则用规则；过敏两边任一方认为有就算有）。"""
import argparse, json, math, os, random, time
from pathlib import Path

from .nlu_data import INTENTS, POL, TASTE, ALLERGENS, DIETS, DIR

OUT = Path("models/nlu_v1")
MAX_LEN = 96


def _torch():
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    return torch


def build(enc, torch):
    nn = torch.nn
    h = enc.config.hidden_size

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc, self.drop = enc, nn.Dropout(0.1)
            self.heads = nn.ModuleDict({"intent": nn.Linear(h, len(INTENTS)), "full": nn.Linear(h, 2), "taste": nn.Linear(h, len(TASTE)),
                                        "allergens": nn.Linear(h, len(ALLERGENS)), "diets": nn.Linear(h, len(DIETS)), "pol": nn.Linear(h, len(POL))})

        def forward(self, ids, mask):
            return self.drop(self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
    return Net()


def load_rows(sp):
    return [json.loads(l) for l in open(DIR / f"{sp}_v1.jsonl", encoding="utf-8")]


def batch_loss(net, tok, rows, torch, w_pol, pos_weight):
    F = torch.nn.functional
    enc = tok([r["input"] for r in rows], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    z = net(enc["input_ids"], enc["attention_mask"])
    loss, n = 0.0, 0
    sent = [i for i, r in enumerate(rows) if r["kind"] == "sent"]
    ment = [i for i, r in enumerate(rows) if r["kind"] == "mention"]
    for key, k in (("intent", len(INTENTS)), ("full", 2), ("taste", len(TASTE))):
        idx = [i for i in sent if rows[i][key] >= 0]
        if idx:
            loss = loss + F.cross_entropy(net.heads[key](z[idx]), torch.tensor([rows[i][key] for i in idx]))
            n += 1
    for key in ("allergens", "diets"):
        idx = [i for i in sent if rows[i][key] is not None]
        if idx:                                                       # 有过敏 / 忌口的句子少：“有”的那一类加权（不然模型学成一律“没有”）
            loss = loss + F.binary_cross_entropy_with_logits(net.heads[key](z[idx]), torch.tensor([rows[i][key] for i in idx], dtype=torch.float),
                                                             pos_weight=pos_weight[key])
            n += 1
    if ment:
        loss = loss + F.cross_entropy(net.heads["pol"](z[ment]), torch.tensor([rows[i]["pol"] for i in ment]), weight=w_pol)
        n += 1
    return loss / max(1, n)


def allergy_probs(net, tok, rows, torch, key="allergens", bs=64):
    """验证集里有答案的整句：[(9 类的概率, 9 类的答案)]。"""
    out = []
    net.eval()
    with torch.no_grad():
        rs = [r for r in rows if r["kind"] == "sent" and r[key] is not None]
        for i in range(0, len(rs), bs):
            b = rs[i:i + bs]
            enc = tok([r["input"] for r in b], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            pr = torch.sigmoid(net.heads[key](net(enc["input_ids"], enc["attention_mask"]))).tolist()
            out += list(zip(pr, [r[key] for r in b]))
    net.train()
    return out


def recall_at(pairs, th):
    """按“有”算：该认出的认出了几个（召回）、认出的里面对的有几个（准确）。"""
    tp = sum(1 for p, y in pairs for a, b in zip(p, y) if b and a >= th)
    pos = sum(1 for _, y in pairs for b in y if b)
    pred = sum(1 for p, _ in pairs for a in p if a >= th)
    return tp / max(1, pos), tp / max(1, pred), pos


def pick_th(pairs, want=0.95):
    """在验证集上挑门槛：召回 ≥ 95% 的最高门槛（宁可多避开）；都达不到就取召回最高的。"""
    ths = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    ok = [t for t in ths if recall_at(pairs, t)[0] >= want]
    return ok[0] if ok else max(ths, key=lambda t: recall_at(pairs, t)[0])


def evaluate(net, tok, rows, torch, bs=64):
    """验证集：各项正确率；过敏 / 忌口看“有”的召回（每类对错的正确率被大量“没有”撑高，没意义）。"""
    net.eval()
    hit = {k: [0, 0] for k in ("intent", "full", "taste", "pol")}
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]
            enc = tok([r["input"] for r in b], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            z = net(enc["input_ids"], enc["attention_mask"])
            for j, r in enumerate(b):
                if r["kind"] == "mention":
                    hit["pol"][0] += int(net.heads["pol"](z[j]).argmax()) == r["pol"]
                    hit["pol"][1] += 1
                    continue
                for key in ("intent", "full", "taste"):
                    if r[key] >= 0:
                        hit[key][0] += int(net.heads[key](z[j]).argmax()) == r[key]
                        hit[key][1] += 1
    net.train()
    out = {k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in hit.items()}
    for key in ("allergens", "diets"):
        rc, pc, pos = recall_at(allergy_probs(net, tok, rows, torch, key), 0.5)
        out[key + "召回"] = (rc if pos else None, pos)
    return out


def train(a):
    torch = _torch()
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tr, va = load_rows("train"), load_rows("val")
    if a.smoke:
        tr, va, a.epochs = random.sample(tr, min(200, len(tr))), va[:100], 1
    tok = AutoTokenizer.from_pretrained(a.base)
    net = build(AutoModel.from_pretrained(a.base), torch)
    cnt = [sum(1 for r in tr if r["kind"] == "mention" and r["pol"] == k) for k in range(len(POL))]
    w_pol = torch.tensor([1.0 / math.sqrt(max(1, c)) for c in cnt])
    w_pol = w_pol / w_pol.mean()                                       # “有”特别多：少的几类加权
    # 过敏 / 忌口每一类：“有”的加权 = 训练集里“没有”和“有”的比例（上限 a.pos_cap）
    pos_weight = {}
    for key, names in (("allergens", ALLERGENS), ("diets", DIETS)):
        ys = [r[key] for r in tr if r["kind"] == "sent" and r[key] is not None]
        pos = [sum(y[k] for y in ys) for k in range(len(names))]
        pos_weight[key] = torch.tensor([min(a.pos_cap, (len(ys) - p) / max(1, p)) for p in pos])
    print("过敏各类“有”的句数：", dict(zip(ALLERGENS, [int(sum(r["allergens"][k] for r in tr if r["kind"] == "sent" and r["allergens"])) for k in range(9)])),
          "加权：", [round(x, 1) for x in pos_weight["allergens"].tolist()], flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(tr) / a.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    print(f"训练 {len(tr)} 条、验证 {len(va)} 条，{a.epochs} 轮 × {math.ceil(len(tr) / a.bs)} 步；底座 {a.base}；态度各类：{dict(zip(POL, cnt))}", flush=True)
    best, t0, log = -1.0, time.time(), []
    net.train()
    for ep in range(1, a.epochs + 1):
        random.shuffle(tr)
        for k in range(0, len(tr), a.bs):
            loss = batch_loss(net, tok, tr[k:k + a.bs], torch, w_pol, pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
            s = k // a.bs + 1
            if s % 50 == 0 or a.smoke:
                done = (ep - 1) * math.ceil(len(tr) / a.bs) + s
                print(f"  第 {ep} 轮 第 {s} 步 loss {loss.item():.3f}，已用 {(time.time() - t0) / 60:.1f} 分钟，"
                      f"预计还要 {(time.time() - t0) / done * (steps - done) / 60:.0f} 分钟", flush=True)
        m = evaluate(net, tok, va, torch)
        score = sum(v for v, n in m.values() if v is not None) / max(1, sum(1 for v, n in m.values() if v is not None))
        log.append({"epoch": ep, "score": round(score, 4), **{k: (round(v, 4) if v is not None else None) for k, (v, n) in m.items()}})
        print(f"第 {ep} 轮验证：" + "，".join(f"{k} {v:.1%}（{n}）" for k, (v, n) in m.items() if v is not None) + f"；平均 {score:.1%}", flush=True)
        if score > best and not a.smoke:
            best = score
            OUT.mkdir(parents=True, exist_ok=True)
            net.enc.save_pretrained(OUT / "enc")
            tok.save_pretrained(OUT / "enc")
            torch.save({k: v for k, v in net.state_dict().items() if k.startswith("heads.")}, OUT / "heads.pt")
            th = pick_th(allergy_probs(net, tok, va, torch))
            rc, pc, pos = recall_at(allergy_probs(net, tok, va, torch), th)
            print(f"  过敏门槛（验证集上召回 ≥ 95% 的最高门槛）：{th}，召回 {rc:.0%}、准确 {pc:.0%}（{pos} 个）", flush=True)
            (OUT / "info.json").write_text(json.dumps({"base": a.base, "epoch": ep, "val": log[-1], "allergy_th": th, "intents": INTENTS, "pol": POL,
                                                       "taste": TASTE, "allergens": ALLERGENS, "diets": DIETS}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
            print(f"  存到 {OUT}（目前最好）", flush=True)
    print(f"完成，用时 {(time.time() - t0) / 60:.0f} 分钟。" + ("（试跑没存模型）" if a.smoke else f"最好的验证平均 {best:.1%}"))


class NLU:
    """训练好的模型：predict(原话, 上下文前缀, 食材位置) → 各项的概率。"""

    def __init__(self, path=OUT):
        torch = _torch()
        from transformers import AutoTokenizer, AutoModel
        self.torch, path = torch, Path(path)
        self.tok = AutoTokenizer.from_pretrained(path / "enc")
        self.net = build(AutoModel.from_pretrained(path / "enc"), torch)
        self.net.load_state_dict(torch.load(path / "heads.pt", map_location="cpu"), strict=False)
        self.net.eval()
        info = json.loads((path / "info.json").read_text(encoding="utf-8")) if (path / "info.json").exists() else {}
        self.allergy_th = info.get("allergy_th", 0.5)               # 过敏的门槛：训练时在验证集上挑的

    def predict(self, text, pre, spans=()):
        """spans：[(开始, 结束)]。返回 {"intent": [3 个概率], "full": p, "taste": [4], "allergens": [9], "diets": [4], "pol": [[5], ...]}。"""
        from .nlu_data import mark
        torch = self.torch
        inputs = [pre + text] + [pre + mark(text, s, e) for s, e in spans]
        with torch.no_grad():
            enc = self.tok(inputs, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            z = self.net(enc["input_ids"], enc["attention_mask"])
            h = self.net.heads
            sm = lambda x: torch.softmax(x, -1).tolist()
            return {"intent": sm(h["intent"](z[0])), "full": sm(h["full"](z[0]))[1], "taste": sm(h["taste"](z[0])),
                    "allergens": torch.sigmoid(h["allergens"](z[0])).tolist(), "diets": torch.sigmoid(h["diets"](z[0])).tolist(),
                    "pol": [sm(h["pol"](z[i])) for i in range(1, len(inputs))]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--base", default="hfl/rbt3")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--bs", type=int, default=32)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--smoke", action="store_true")
    t.add_argument("--pos-cap", type=float, default=30.0, help="过敏 / 忌口“有”的加权上限（加权 = “没有”和“有”的句数比）")
    g = sub.add_parser("diag", help="看已训练模型在验证集上过敏 / 忌口的召回（不看考题）")
    g.add_argument("--path", default=str(OUT))
    a = ap.parse_args(argv)
    if a.cmd == "diag":
        m = NLU(a.path)
        va = load_rows("val")
        L = []
        for key in ("allergens", "diets"):
            pairs = allergy_probs(m.net, m.tok, va, m.torch, key)
            L.append(f"{key} " + "  ".join(f"门槛 {t}：召回 {recall_at(pairs, t)[0]:.0%} 准确 {recall_at(pairs, t)[1]:.0%}" for t in (0.5, 0.3, 0.1))
                     + f"（{recall_at(pairs, 0.5)[2]} 个）")
        # 加上“原话里有根据”这一条（state.allergy_ok）之后：验证集上召回和多认
        import re as _re
        from .state import allergy_ok
        rs = [r for r in va if r["kind"] == "sent" and r["allergens"] is not None]
        pairs = allergy_probs(m.net, m.tok, va, m.torch, "allergens")
        th = m.allergy_th
        for name, gate in (("只看模型", lambda t, a: True), ("加上原话有根据", allergy_ok)):
            tp = fp = pos = 0
            for r, (p, y) in zip(rs, pairs):
                text = _re.sub(r"^\[[^ ]*\] ", "", r["input"])
                for a, pa, ya in zip(ALLERGENS, p, y):
                    hit = pa >= th and gate(text, a)
                    tp += hit and ya
                    fp += hit and not ya
                    pos += ya
            L.append(f"验证集过敏（门槛 {th}）{name}：召回 {tp}/{pos}，多认 {fp} 处（{len(rs)} 句）")
        print("\n".join(L))
        Path("logs").mkdir(exist_ok=True)
        Path("logs/nlu_diag.md").write_text("# 输入理解小模型：验证集上的过敏 / 忌口\n\n" + "\n".join(f"- {x}" for x in L), encoding="utf-8")
        print("（存在 logs/nlu_diag.md）")
        return
    train(a)


if __name__ == "__main__":
    main()
