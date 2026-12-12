"""本地模型耗时统计：读 data/timing.jsonl（app.py 用本地模型时每次生成记一行）。
  python -m agent.timing_report [--last 30]
看什么：
- 读提示（prefill）和逐字生成（decode）各占总时间多少 → 决定往哪个方向优化
- 每次生成平均读多少、写多少字元（token），一次回答大约调用几次模型"""
import argparse, json, statistics as st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/timing.jsonl")
    ap.add_argument("--last", type=int, default=30, help="只看最近多少次生成")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.file, encoding="utf-8") if l.strip()][-a.last:]
    if not rows:
        print("还没有记录：先在网页里用本地模型问几个问题")
        return
    print(f"{'时间':20s}{'读(字元)':>9s}{'读(秒)':>8s}{'写(字元)':>9s}{'写(秒)':>8s}{'写速度':>8s}")
    for r in rows:
        print(f"{r['time']:20s}{r['in_tok']:9d}{r['prefill_s']:8.1f}{r['out_tok']:9d}{r['decode_s']:8.1f}{(r['decode_tok_s'] or 0):8.1f}")
    pre, dec = sum(r["prefill_s"] for r in rows), sum(r["decode_s"] for r in rows)
    tot = pre + dec
    print(f"\n共 {len(rows)} 次生成，总耗时 {tot:.0f} 秒：读提示 {pre:.0f} 秒（{pre / tot:.0%}），逐字生成 {dec:.0f} 秒（{dec / tot:.0%}）")
    print(f"平均每次：读 {st.mean(r['in_tok'] for r in rows):.0f} 字元、写 {st.mean(r['out_tok'] for r in rows):.0f} 字元；"
          f"写速度中位数 {st.median([r['decode_tok_s'] for r in rows if r['decode_tok_s']] or [0]):.1f} 字元/秒，"
          f"读速度中位数 {st.median([r['prefill_tok_s'] for r in rows if r['prefill_tok_s']] or [0]):.0f} 字元/秒")
    print("（字元 = token，中文大约 1 个字 ≈ 1 个字元）")


if __name__ == "__main__":
    main()
