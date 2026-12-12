"""用现在的程序，把存下来的对话从头重放一遍状态卡（不调模型、不花钱）。
造数据时老师看到的状态卡，是当时的程序生成的；识别规则改了以后，用这里重新生成，
救数据（rescue.py）和“识别准确率考题”（intent_eval.py）都用它。
重放和生成时的流程一致：每轮 update（认用户的话）→ expectations → note（附在原话后面的说明）→ 老师回答 → after_answer。
画像（过敏 / 忌口）取老师在这一轮调用 update_profile 记下的。"""
import copy
from ..state import DialogState
from .. import policy as P

CARD_HEAD = "\n\n（对话状态，供参考："


def replay(conv, kb):
    """逐轮返回 dict：k、before（这一轮开始前的状态，深拷贝）、diff、ref、note（新程序附的说明）、sent（原话 + 说明）、profile。"""
    st, prof = DialogState(), {}
    for k, t in enumerate(conv["turns"]):
        before = copy.deepcopy(st)
        d, ref = st.update(t["utterance"], kb)
        ex = P.expectations(d, ref, st, kb)
        note = st.note(d, ref, ex, prof)
        yield {"k": k, "before": before, "diff": d, "ref": ref, "expects": ex, "note": note,
               "sent": t["utterance"] + ("\n\n" + note if note else ""), "profile": dict(prof), "state": st}
        for s in t["traj"]:
            if s["tool"] == "update_profile":
                for key in ("allergens", "diets", "dislikes"):
                    prof[key] = sorted(set(prof.get(key, [])) | set((s.get("args") or {}).get(key, [])))
        st.after_answer(t["utterance"], t["final"], t["answer"], t["traj"], kb)
