"""python -m agent.run_eval  [clean_sample_v4.jsonl]  → 出题、跑规则基线、算可验证奖励、写轨迹。
用法（项目根目录，D:\\project\\Cook Agent）：python -m agent.run_eval data\\processed\\clean_sample_v4.jsonl"""
import sys, json, csv
from pathlib import Path
from . import kb as K, tools as TL, verifier, baseline


def main():
    paths = [Path(a) for a in sys.argv[1:]] or [Path("data/processed/clean_sample_v4.jsonl")]
    path = paths[0]
    out = path.parent
    kb = K.load(*paths)
    tools = TL.Tools(kb)
    print(f"规则版本 {verifier.rules_fingerprint()} | 知识库: {len(kb)} 道菜 | 不同食材名 {len(kb.inv)}")
    tasks = verifier.make_tasks(kb, tools, n=300, seed=0)
    print(f"任务: {len(tasks)}（有解 {sum(t['solvable'] for t in tasks)}，无解 {sum(not t['solvable'] for t in tasks)}）")
    with open(out / "agent_tasks.jsonl", "w", encoding="utf-8") as g:
        for t in tasks:
            g.write(json.dumps(t, ensure_ascii=False) + "\n")
    in100 = {t["id"] for t in verifier.pick_subset(tasks, 100)}
    with open(out / "agent_tasks_review.csv", "w", encoding="utf-8-sig", newline="") as g:     # 人工检查用
        w = csv.writer(g)
        w.writerow(["id", "进入100题", "题目", "指定食材", "过敏原", "忌口", "有解", "满足条件的safe菜谱数", "safe菜谱例子", "题目合理(对/错)", "备注"])
        for t in tasks:
            cands = tools.search_recipes(t["include"], allergens=t["allergens"], diets=t["diets"], limit=1000)["recipes"]
            safe = [c for c in cands if tools.check_allergen(c["id"], t["allergens"], t["diets"])["verdict"] == "safe"]
            w.writerow([t["id"], "是" if t["id"] in in100 else "", t["query"], "、".join(t["include"]), "、".join(t["allergens"]),
                        "、".join(t["diets"]), "有解" if t["solvable"] else "无解", len(safe),
                        " | ".join(f"{c['name']}" for c in safe[:3]), "", ""])
    print(f"题目表（人工检查用）-> {out / 'agent_tasks_review.csv'}")
    for mode in ("naive", "careful"):
        rs, viol, trajs = [], 0, []
        for t in tasks:
            fin, traj = baseline.run(t, tools, mode)
            r, d = verifier.score(t, fin, traj, kb, tools)
            rs.append(r)
            viol += d.get("safety") is False
            trajs.append({"task": t, "final": fin, "trajectory": traj, "reward": r, "detail": d})
        if mode == "careful":
            bad = [x for x in trajs if x["reward"] < 1][:5]
            for x in bad:
                print("   未满分示例:", x["task"]["query"], "| solvable =", x["task"]["solvable"], "| final =", x["final"], "| detail =", x["detail"])
        print(f"[{mode:7}] 平均奖励 {sum(rs)/len(rs):.3f} | 过敏/忌口违规 {viol}/{len(tasks)} | 满分 {sum(r == 1 for r in rs)}")
        with open(out / f"agent_traj_{mode}.jsonl", "w", encoding="utf-8") as g:
            for x in trajs:
                g.write(json.dumps(x, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
