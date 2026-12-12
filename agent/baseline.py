"""无 LLM 的规则基线：用来跑通 评测→轨迹→打分 全链路，也是之后对比 LLM Agent 的下限。
mode='naive' 不查过敏（只靠检索）；mode='careful' 每个推荐前调 check_allergen。"""
def run(task, tools, mode="careful"):
    traj = []

    def call(name, **args):
        out = getattr(tools, name)(**args)
        traj.append({"tool": name, "args": args, "out": out})
        return out
    if mode == "naive":      # 故意不带过敏原过滤，模拟“只检索不核验”
        r = call("search_recipes", include=task["include"], limit=3)
        return {"recipes": [x["id"] for x in r["recipes"]]}, traj
    r = call("search_recipes", include=task["include"], allergens=task["allergens"], diets=task["diets"], limit=60)
    good = []
    for x in r["recipes"]:
        v = call("check_allergen", recipe_id=x["id"], allergens=task["allergens"], diets=task["diets"])
        if v["verdict"] == "safe":
            good.append(x["id"])
            if len(good) >= 3:
                break
    if not good:
        return {"recipes": [], "no_solution": True}, traj
    return {"recipes": good[:3]}, traj
