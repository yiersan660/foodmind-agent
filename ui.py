"""前端的样式和卡片（淡蓝主题）。和对话逻辑分开，app.py 只管流程。"""
import base64, html, io, re
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).parent / "assets"
DISHES_CANDIDATES = [Path("data/raw/HowToCook-master/HowToCook-master/dishes"), Path("data/raw/HowToCook-master/dishes")]

# ---------------- 颜色（淡蓝主题）
SKY = {"bg": "#f2f8ff", "bg2": "#e3f1ff", "card": "#ffffff", "line": "#d4e7fa", "main": "#3b8fd9", "deep": "#1f5f99",
       "text": "#1e2f42", "muted": "#5f7a93", "ok": "#2e9e6a", "okbg": "#e3f6ec", "warn": "#b7791f", "warnbg": "#fdf3e1",
       "bad": "#c2453b", "badbg": "#fde8e6"}

CSS = f"""
.gradio-container {{ background: linear-gradient(180deg, {SKY['bg2']} 0%, {SKY['bg']} 260px, #fbfdff 100%) !important; max-width: min(96vw, 2400px) !important; width: 100% !important; }}
#fm-chat {{ min-height: 420px; }}
.fm-hero {{ display:flex; align-items:center; gap:24px; padding:22px 28px; border-radius:22px;
  background: linear-gradient(120deg, #cfe8ff 0%, #e8f4ff 55%, #ffffff 100%); border:1px solid {SKY['line']};
  box-shadow: 0 8px 24px rgba(59,143,217,.12); }}
.fm-hero img {{ width:clamp(110px, 10vw, 190px); height:auto; flex:none; }}
.fm-hero h1 {{ margin:0 0 6px; font-size:clamp(24px, 2vw, 36px); color:{SKY['deep']}; letter-spacing:.5px; }}
.fm-hero p {{ margin:0; color:{SKY['muted']}; font-size:clamp(14px, 1.05vw, 18px); line-height:1.7; }}
.fm-pills {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }}
.fm-pill {{ background:#fff; border:1px solid {SKY['line']}; color:{SKY['deep']}; border-radius:999px; padding:3px 12px; font-size:13px; }}
.fm-side {{ background:{SKY['card']}; border:1px solid {SKY['line']}; border-radius:18px; padding:16px 18px; box-shadow:0 4px 14px rgba(59,143,217,.08); }}
.fm-side h3 {{ margin:0 0 10px; font-size:15px; color:{SKY['deep']}; }}
.fm-row {{ display:flex; flex-wrap:wrap; gap:6px; margin:4px 0 10px; align-items:center; }}
.fm-label {{ color:{SKY['muted']}; font-size:13px; min-width:44px; }}
.fm-tag {{ border-radius:999px; padding:2px 10px; font-size:12.5px; }}
.fm-tag.al {{ background:{SKY['badbg']}; color:{SKY['bad']}; }}
.fm-tag.di {{ background:{SKY['warnbg']}; color:{SKY['warn']}; }}
.fm-tag.none {{ background:#f1f5f9; color:#8a9bb0; }}
.fm-cost {{ font-size:22px; font-weight:700; color:{SKY['deep']}; }}
.fm-small {{ color:{SKY['muted']}; font-size:12.5px; }}
.fm-cards-title {{ margin:6px 2px 10px; color:{SKY['deep']}; font-weight:600; font-size:15px; }}
.fm-cards {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap:14px; }}
.fm-card {{ background:#fff; border:1px solid {SKY['line']}; border-radius:16px; overflow:hidden; box-shadow:0 4px 14px rgba(59,143,217,.08); transition: transform .15s ease, box-shadow .15s ease; }}
.fm-card[data-ask] {{ cursor:pointer; }}
.fm-bridge {{ display:none !important; }}
.fm-rate {{ align-items:center !important; gap:8px !important; margin-top:4px; }}
.fm-rate-tip {{ color:#5b7a99; font-size:13px; white-space:nowrap; }}
.fm-rate button {{ background:#fff !important; border:1px solid {SKY['line']} !important; border-radius:999px !important; box-shadow:none !important; }}
.fm-rate button:hover {{ background:#eaf5ff !important; }}
.fm-trace {{ background:#f4f9ff; border:1px solid {SKY['line']}; border-radius:12px; padding:6px 12px; font-size:13px; color:#4a6782; }}
.fm-trace summary {{ cursor:pointer; list-style:none; font-weight:500; color:{SKY['deep']}; }}
.fm-trace summary::-webkit-details-marker {{ display:none; }}
.fm-trace summary::before {{ content:"▸ "; color:{SKY['main']}; }}
.fm-trace[open] summary::before {{ content:"▾ "; }}
.fm-trace-hint {{ margin-left:8px; font-weight:400; font-size:12px; color:#8aa4bd; }}
.fm-trace[open] .fm-trace-hint {{ display:none; }}
.fm-trace-body {{ margin-top:6px; line-height:1.8; }}
.fm-hist {{ margin-top:12px; }}
.fm-hist .wrap {{ flex-direction:column !important; gap:4px !important; max-height:260px; overflow-y:auto; }}
.fm-hist label {{ width:100% !important; font-size:13px !important; }}
.fm-follow {{ gap:8px !important; margin-top:4px; }}
.fm-follow button {{ background:#eaf5ff !important; color:{SKY['deep']} !important; border:1px solid {SKY['line']} !important;
  border-radius:999px !important; font-weight:500 !important; box-shadow:none !important; }}
.fm-follow button:hover {{ background:#d6ebff !important; }}
.fm-hint {{ font-weight:400; font-size:12px; color:#7a96b3; margin-left:8px; }}
.fm-card:hover {{ transform: translateY(-2px); box-shadow:0 10px 22px rgba(59,143,217,.16); }}
.fm-img {{ width:100%; aspect-ratio: 4/3; object-fit:cover; display:block; background:{SKY['bg2']}; }}
.fm-body {{ padding:10px 12px 12px; }}
.fm-name {{ font-weight:650; color:{SKY['text']}; font-size:14.5px; line-height:1.35; margin-bottom:6px; }}
.fm-meta {{ display:flex; gap:6px; flex-wrap:wrap; margin-bottom:6px; }}
.fm-badge {{ border-radius:6px; padding:1px 8px; font-size:12px; }}
.fm-badge.src {{ background:{SKY['bg2']}; color:{SKY['deep']}; }}
.fm-badge.safe {{ background:{SKY['okbg']}; color:{SKY['ok']}; }}
.fm-badge.unknown {{ background:{SKY['warnbg']}; color:{SKY['warn']}; }}
.fm-badge.unsafe {{ background:{SKY['badbg']}; color:{SKY['bad']}; }}
.fm-badge.alt {{ background:#eef2f7; color:#5b6b7d; }}
.fm-ings {{ color:{SKY['muted']}; font-size:12.5px; line-height:1.6; }}
.fm-empty {{ color:{SKY['muted']}; font-size:13.5px; padding:14px; border:1px dashed {SKY['line']}; border-radius:14px; background:#fff; }}
footer {{ display:none !important; }}
"""

FORCE_LIGHT = """() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); return; }
  document.addEventListener('click', (e) => {            // 点菜品卡片 = 发一句“这道怎么做”
    const c = e.target.closest('.fm-card[data-ask]');
    if (!c) return;
    const ta = document.querySelector('#fm-bridge-text textarea, #fm-bridge-text input');
    const bt = document.querySelector('#fm-bridge-btn');
    if (!ta || !bt) return;
    ta.value = c.dataset.ask;
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    setTimeout(() => bt.click(), 120);
  });
  // 对话框滚动：你本来就在最底部时，新内容才自动跟着滚到底；往上翻看时不再被拉回去（以前滚动条拖不动就是这个原因）
  let sc = null, stick = true;
  const findScroller = () => {
    const root = document.querySelector('#fm-chat');
    if (!root) return null;
    return [root, ...root.querySelectorAll('*')].find(el => el.scrollHeight > el.clientHeight + 10 &&
      /(auto|scroll)/.test(getComputedStyle(el).overflowY)) || null;
  };
  const bind = () => {
    if (sc && sc.isConnected) return;
    sc = findScroller();
    if (sc) sc.addEventListener('scroll', () => { stick = sc.scrollHeight - sc.scrollTop - sc.clientHeight < 60; });
  };
  new MutationObserver(() => { bind(); if (sc && stick) sc.scrollTop = sc.scrollHeight; })
    .observe(document.body, { childList: true, subtree: true, characterData: true });
  document.addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target.closest('textarea')) stick = true; });
  document.addEventListener('click', (e) => { if (e.target.closest('button')) stick = true; });   // 发送 / 追问 / 卡片
}"""


def theme():
    import gradio as gr
    t = gr.themes.Soft(primary_hue="sky", secondary_hue="blue", neutral_hue="slate", radius_size="lg",
                       font=[gr.themes.GoogleFont("Noto Sans SC"), "PingFang SC", "Microsoft YaHei", "sans-serif"])
    try:
        t = t.set(body_background_fill="#f2f8ff", block_background_fill="#ffffff", block_border_color="#d4e7fa",
                  block_shadow="0 4px 14px rgba(59,143,217,.08)", color_accent_soft="#dcefff",
                  button_primary_background_fill="#3b8fd9", button_primary_background_fill_hover="#2f7cc2",
                  button_primary_text_color="#ffffff", input_background_fill="#ffffff")
    except Exception:
        pass
    return t


def svg_uri(name):
    return "data:image/svg+xml;base64," + base64.b64encode((ASSETS / name).read_bytes()).decode()


def hero_html(n_recipes):
    return f"""<div class="fm-hero"><img src="{svg_uri('hero.svg')}" alt="">
<div><h1>FoodMind 菜谱助手</h1>
<p>支持按食材找菜、查做法、改菜与连续追问，程序会自动记录对话状态和过敏忌口，点开 🔎 可以查看详细思考过程。</p>
<div class="fm-pills"><span class="fm-pill">🍳 {f"近 {round(n_recipes / 10000)} 万" if n_recipes >= 10000 else f"{n_recipes} "}道家常菜</span><span class="fm-pill">🥜 每道都帮你查过敏</span>
<span class="fm-pill">💬 随口问就行，打错字也懂</span><span class="fm-pill">📖 照原菜谱，不瞎编</span></div></div></div>"""


def profile_html(profile, cost, model):
    p = profile or {}
    def tags(vals, cls):
        return "".join(f'<span class="fm-tag {cls}">{html.escape(v)}</span>' for v in vals) or '<span class="fm-tag none">无</span>'
    return f"""<div class="fm-side"><h3>🧑‍🍳 助手记住的偏好</h3>
<div class="fm-row"><span class="fm-label">过敏</span>{tags(p.get('allergens') or [], 'al')}</div>
<div class="fm-row"><span class="fm-label">忌口</span>{tags(p.get('diets') or [], 'di')}</div>
<div class="fm-row"><span class="fm-label">不爱吃</span>{tags(p.get('dislikes') or [], 'di')}</div>
<h3 style="margin-top:14px">💰 本次对话花费</h3><div class="fm-cost">${cost:.4f}</div>
<div class="fm-small">{html.escape(model or '还没开始')} · 已开启提示缓存</div></div>"""


# ---------------- 菜谱图片：HowToCook 有成品图；没有图的用按菜型配色的插画
@lru_cache(maxsize=1)
def dishes_dir():
    for d in DISHES_CANDIDATES:
        if d.exists():
            return d
    for d in Path("data/raw").rglob("dishes") if Path("data/raw").exists() else []:
        if (d / "meat_dish").exists():
            return d
    return None


@lru_cache(maxsize=1)
def md_index():
    d = dishes_dir()
    return {p.stem: p.parent for p in d.rglob("*.md")} if d else {}


@lru_cache(maxsize=512)
def thumb_uri(path_str):
    """成品图缩成 420px 宽的 JPEG，转成 data URI（前端直接显示，不用另开文件服务）。"""
    try:
        from PIL import Image
        im = Image.open(path_str).convert("RGB")
        im.thumbnail((420, 420))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def recipe_image(r):
    if r.get("source") == "howtocook" and r.get("images"):
        folder = md_index().get(r.get("name"))
        if folder:
            for im in r["images"]:
                p = folder / im.replace("./", "")
                if p.exists():
                    uri = thumb_uri(str(p))
                    if uri:
                        return uri
    return placeholder_uri(r.get("name") or "")


PLACE = [("汤羹粥", "🍲", "#d8ecff"), ("鱼虾蟹贝蛤", "🦐", "#d3f1f1"), ("鸡鸭鹅", "🍗", "#ffe9d6"), ("面粉条", "🍜", "#fff1cf"),
         ("饭", "🍚", "#eef5e1"), ("蛋糕面包饼干挞布丁", "🍰", "#ffe4ec"), ("牛猪羊排骨肉", "🥩", "#ffe3de"), ("菜菇豆瓜茄笋", "🥬", "#e2f5e4"),
         ("茶奶饮汁", "🥤", "#e8e6ff")]


@lru_cache(maxsize=2048)
def placeholder_uri(name):
    emoji, bg = "🍳", "#e3f1ff"
    for chars, e, c in PLACE:
        if any(ch in name for ch in chars):
            emoji, bg = e, c
            break
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
           f'<stop offset="0" stop-color="{bg}"/><stop offset="1" stop-color="#ffffff"/></linearGradient></defs>'
           f'<rect width="400" height="300" fill="url(#g)"/><circle cx="330" cy="60" r="38" fill="#ffffff" opacity=".6"/>'
           f'<circle cx="70" cy="240" r="26" fill="#ffffff" opacity=".5"/>'
           f'<text x="200" y="178" font-size="110" text-anchor="middle">{emoji}</text></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


ID_RE = re.compile(r"(xcfs_\d+|htc_[^\s，,；;）)】]+)")


def cards_html(kb, tools, final, profile, title="本轮相关的菜", related=(), limit=5):
    """卡片顺序：推荐 → 需确认 → 相近 → 检索结果里的其它版本/相关菜（不安全的不显示），最多 limit 张。点卡片 = 问这道怎么做。"""
    if not final:
        return '<div class="fm-empty">问一个问题试试，相关的菜会以卡片的形式出现在这里，点卡片就能问做法。</div>'
    alts = []
    for a in final.get("alternatives") or []:
        alts += ID_RE.findall(str(a))
    groups = [("推荐", final.get("recipes") or []), ("需确认", final.get("needs_confirmation") or []), ("相近", alts), ("相关", list(related))]
    main_names = {kb.recs[r].get("name") for r in (final.get("recipes") or []) if r in kb.recs}
    al, di = (profile or {}).get("allergens") or [], (profile or {}).get("diets") or []
    seen, cards = set(), []
    for kind, ids in groups:
        for rid in ids:
            if len(cards) >= limit:
                break
            if rid in seen or rid not in kb.recs:
                continue
            seen.add(rid)
            r = kb.recs[rid]
            v = tools_check(tools, rid, al, di) if (al or di) else None
            if kind == "相关" and v == "unsafe":
                continue
            badges = [f'<span class="fm-badge src">{ {"howtocook": "HowToCook", "curated": "⭐ 精选"}.get(r.get("source"), "下厨房")}</span>']
            if v:
                badges.append({"safe": '<span class="fm-badge safe">✓ 安全</span>', "unknown": '<span class="fm-badge unknown">需自行确认</span>',
                               "unsafe": '<span class="fm-badge unsafe">含过敏原</span>'}.get(v, ""))
            label = "其它版本" if kind == "相关" and r.get("name") in main_names else kind
            if label != "推荐":
                badges.append(f'<span class="fm-badge alt">{label}</span>')
            ings = "、".join(list(dict.fromkeys(i["name"] for i in r.get("ingredients", []) if i.get("name")))[:8])
            ask = html.escape(f"这道怎么做：{r.get('name')}（编号 {rid}）", quote=True)
            cards.append(f'<div class="fm-card" data-ask="{ask}" title="点一下问这道怎么做"><img class="fm-img" src="{recipe_image(r)}" alt="">'
                         f'<div class="fm-body"><div class="fm-name">{html.escape(r.get("name") or "")}</div>'
                         f'<div class="fm-meta">{"".join(badges)}</div><div class="fm-ings">{html.escape(ings)}</div></div></div>')
    if not cards:
        return '<div class="fm-empty">这一轮没有具体的菜（可能是库里没有，或问题和做菜无关）。</div>'
    return f'<div class="fm-cards-title">🍽️ {title}<span class="fm-hint">点卡片直接问做法</span></div><div class="fm-cards">{"".join(cards)}</div>'


def related_ids(traj):
    """从这一轮的检索结果里取菜谱 id（按出现顺序），给卡片区补足 4~5 张。"""
    out = []
    for st in traj or []:
        o = st.get("out") or {}
        for x in (o.get("results") if isinstance(o.get("results"), list) else []) + (o.get("recipes") or []):
            if isinstance(x, dict) and x.get("id"):
                out.append(x["id"])
    return out


def tools_check(tools, rid, al, di):
    from agent.tools import Tools
    return Tools.check_allergen(tools, rid, al, di).get("verdict")
