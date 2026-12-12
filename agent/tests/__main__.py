"""跑全部测试，最后给一张汇总表。
  python -m agent.tests            全部
  python -m agent.tests dialog gen 只跑名字里带这些词的
每组单独开一个进程跑（互不影响，和单独运行完全一样）；任何一组失败，退出码非 0。
缺少不随仓库分发的数据（菜谱库、训练数据等 data/ 下的文件）的那几组记为“跳过”，不算失败。"""
import os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None):
    want = argv if argv is not None else sys.argv[1:]
    mods = sorted(p.stem for p in HERE.glob("test_*.py"))
    if want:
        mods = [m for m in mods if any(w in m for w in want)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    rows, failed, skipped = [], 0, 0
    for m in mods:
        t0 = time.time()
        p = subprocess.run([sys.executable, "-m", f"agent.tests.{m}"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, cwd=HERE.parent.parent)
        out = (p.stdout + p.stderr).strip().splitlines()
        ok = p.returncode == 0
        miss = None if ok else re.search(r"FileNotFoundError: .*?'((?:data|models)/[^']+)'", "\n".join(out))
        if miss:
            skipped += 1
            rows.append((m, True, time.time() - t0, ""))
            print(f"– {m:<22} {time.time() - t0:5.1f}s  跳过：缺少数据 {miss.group(1)}（不随仓库分发）", flush=True)
            continue
        failed += not ok
        last = next((x for x in reversed(out) if "通过" in x), out[-1] if out else "")   # 汇总行（有的测试最后还会打印日志）
        rows.append((m, ok, time.time() - t0, last))
        print(f"{'✓' if ok else '✗'} {m:<22} {time.time() - t0:5.1f}s  {last[:90]}", flush=True)
        if not ok:
            print("\n".join("    " + x for x in out[-25:]))
    print(f"\n{len(rows) - failed - skipped}/{len(rows)} 组通过" + (f"，{skipped} 组因缺少数据跳过" if skipped else "") + ("" if not failed else f"，{failed} 组失败"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
