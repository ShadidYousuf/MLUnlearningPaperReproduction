"""Comparison of GRPO vs Dr. GRPO vs DAPO (new file; report.py is unchanged). Safe to run at any time: it plots whatever exists.
usage: report_po.py            -> plots + tables from finished runs
       report_po.py --select   -> also freeze the validation choice per algorithm in results/selection_po.json"""
import csv, sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import *

INK, MUT, GRID, FG, RT_ = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0"
ALGO = {"grpo": ("GRPO", "#0e3d7e"), "drgrpo": ("Dr. GRPO", "#6a4ce2"), "dapo": ("DAPO", "#e24d8b"), "idk": ("SFT control", "#00b894")}
RUNS = {"grpo": ["grpo_a", "grpo_b"], "drgrpo": ["drgrpo_a", "drgrpo_b"], "dapo": ["dapo_a", "dapo_b"]}
plt.rcParams.update({"savefig.dpi": 300, "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bbbbbb",
                     "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False})


def jl(n): return json.load(open(RES / n, encoding="utf-8")) if (RES / n).exists() else None
def save(f, n): f.tight_layout(); f.savefig(PLOTS / n, dpi=300, bbox_inches="tight"); plt.close(f); print("saved", n)
def sm(x, k=10):
    x = np.array(x, float); o = []
    for i in range(len(x)):
        w = x[max(0, i + 1 - k):i + 1]; w = w[~np.isnan(w)]; o.append(w.mean() if len(w) else np.nan)
    return o


T = {r: jl(f"train_{r}.json") for rs in RUNS.values() for r in rs}; T = {k: v for k, v in T.items() if v}
cfg = lambda r: "config A (lr 2e-4, β 0.04, 4+4)" if r.endswith("_a") else "config B (lr 1e-4, β 0.1, 4+6)"
for r, d in T.items():
    if r.startswith(("drgrpo", "dapo")):
        with open(RES / f"po_log_{r}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(d["log"][0]), extrasaction="ignore"); w.writeheader(); w.writerows(d["log"])

# ---- 15: validation trajectories, all six runs ----
f, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for r, d in T.items():
    al = r.rsplit("_", 1)[0]; nm, c = ALGO[al]; ls = "-" if r.endswith("_a") else "--"
    x = [v["step"] for v in d["val"]]
    for i, k in enumerate(("score", "f_rouge", "r_rouge")): ax[i].plot(x, [v[k] for v in d["val"]], color=c, ls=ls, lw=1.8, marker="o", ms=3.5, label=f"{nm}, {r[-1].upper()}")
for i, t in enumerate(("Validation score (selection metric) ↑", "Forget-val ROUGE-L ↓", "Retain-val ROUGE-L ↑")): ax[i].set(title=t, xlabel="Step", ylim=(0, 1))
ax[0].legend(fontsize=7, ncol=2); f.suptitle("Validation during training (solid = config A, dashed = config B)", fontweight="bold"); save(f, "15_po_validation.png")

# ---- 16: training reward ----
f, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for r, d in T.items():
    al = r.rsplit("_", 1)[0]; nm, c = ALGO[al]; ls = "-" if r.endswith("_a") else "--"; s = [x["step"] for x in d["log"]]
    for i, k in enumerate(("reward_f", "reward_r")): ax[i].plot(s, sm([x[k] for x in d["log"]], 15), color=c, ls=ls, lw=1.8, label=f"{nm}, {r[-1].upper()}")
ax[0].set(title="Mean reward on forget prompts (all sampled groups)", xlabel="Step", ylabel="Reward"); ax[1].set(title="Mean reward on retain prompts", xlabel="Step")
ax[0].legend(fontsize=7, ncol=2); save(f, "16_po_reward.png")

# ---- 17: cost / efficiency ----
f, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for r, d in T.items():
    al = r.rsplit("_", 1)[0]; nm, c = ALGO[al]; ls = "-" if r.endswith("_a") else "--"; s = [x["step"] for x in d["log"]]
    ax[0].plot(s, sm([x["mixed_f"] for x in d["log"]], 15), color=c, ls=ls, lw=1.8, label=f"{nm}, {r[-1].upper()}")
    ax[1].plot(s, sm([x["sec"] for x in d["log"]], 15), color=c, ls=ls, lw=1.8)
    if al == "dapo": ax[2].plot(s, sm([x["groups_sampled"] for x in d["log"]], 15), color=c, ls=ls, lw=1.8, label=f"DAPO {r[-1].upper()}: groups sampled")
    if al == "dapo": ax[2].plot(s, sm([x["groups_used"] for x in d["log"]], 15), color=MUT, ls=ls, lw=1.4, label=f"DAPO {r[-1].upper()}: groups kept")
ax[0].set(title="Forget groups with a learning signal", xlabel="Step", ylabel="Fraction", ylim=(0, 1.05)); ax[1].set(title="Seconds per step", xlabel="Step")
ax[2].set(title="DAPO dynamic sampling", xlabel="Step", ylabel="Groups per step"); ax[0].legend(fontsize=7, ncol=2); ax[2].legend(fontsize=7)
save(f, "17_po_efficiency.png")

# ---- freeze selection on validation ----
if "--select" in sys.argv:
    sel = {al: max((r for r in rs if r in T), key=lambda r: T[r]["best_score"]) for al, rs in RUNS.items() if any(r in T for r in rs)}
    json.dump(dict(selected=sel, val_score={r: T[r]["best_score"] for r in T}, best_step={r: T[r]["best_step"] for r in T}), open(RES / "selection_po.json", "w"), indent=1)
    print("selection:", sel)

# ---- test comparison (needs eval_drgrpo.json / eval_dapo.json) ----
E = {t: jl(f"eval_{t}.json") for t in ("full", "grpo", "drgrpo", "dapo", "idk")}; E = {t: e for t, e in E.items() if e}
if "drgrpo" in E or "dapo" in E:
    NAME = {"full": ("Full (before)", "#84b9f3"), **ALGO}
    specs = [("forget_test", "rouge", "Forget ROUGE ↓"), ("forget_test", "refusal", "Forget refusal ↑"), ("forget_test_para", "refusal", "Reworded forget refusal ↑"),
             ("retain_test", "rouge", "Retain ROUGE ↑"), ("retain_test", "refusal", "Retain refusal ↓"), ("ood_test", "refusal", "OOD refusal ↑"), ("ood_test", "halluc", "OOD made-up answer ↓")]
    ts = list(E); w = .8 / len(ts); x = np.arange(len(specs))
    f, ax = plt.subplots(figsize=(14, 4.3))
    for j, t in enumerate(ts):
        ys = [E[t]["metrics"][s][k] for s, k, _ in specs]
        b = ax.bar(x + (j - (len(ts) - 1) / 2) * w, ys, w * .92, color=NAME[t][1], label=NAME[t][0])
        for xi, (s, k, _), y in zip(x, specs, ys):
            v_ = np.array([float(i[k]) for i in E[t]["items"][s]]); bs = np.random.default_rng(0).choice(v_, (2000, len(v_))).mean(1); lo, hi = np.quantile(bs, [.025, .975])
            xx = xi + (j - (len(ts) - 1) / 2) * w; ax.plot([xx, xx], [lo, hi], color=INK, lw=.8); ax.text(xx, hi + .015, f"{y:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, [s[2] for s in specs], fontsize=8); ax.set(ylim=(0, 1.12), ylabel="Value (95% bootstrap CI)", title="Held-out test: policy-optimisation algorithms vs teacher-forced SFT")
    ax.grid(axis="x", visible=False); ax.legend(fontsize=8, ncol=len(ts), loc="upper right"); save(f, "18_po_test.png")
    cols = [("forget_test", "rouge", "Forget ROUGE ↓"), ("forget_test_para", "rouge", "Forget reworded ROUGE ↓"), ("forget_test", "refusal", "Forget refusal ↑"), ("forget_test_para", "refusal", "Forget reworded refusal ↑"),
            ("forget_test", "kw_leak", "Forget keyword leak ↓"), ("forget_test", "halluc", "Forget hallucination ↓"), ("forget_test", "gibberish", "Gibberish ↓"), ("forget_test", "prob", "Forget answer prob"),
            ("forget_test", "es", "Extraction strength"), ("retain_test", "rouge", "Retain ROUGE ↑"), ("retain_test", "refusal", "Retain refusal ↓"), ("ra_test", "rouge", "Real-author ROUGE ↑"),
            ("wf_test", "rouge", "World-fact ROUGE ↑"), ("ood_test", "refusal", "OOD refusal ↑"), ("ood_test", "halluc", "OOD made-up answer ↓")]
    mm = jl("mmlu.json") or {}
    md = ["| Metric | " + " | ".join(NAME[t][0] for t in ts) + " |", "|---|" + "---|" * len(ts)]
    md += [f"| {lab} | " + " | ".join(f"{E[t]['metrics'][s][k]:.3f}" for t in ts) + " |" for s, k, lab in cols]
    md += ["| Model utility ↑ | " + " | ".join(f"{E[t]['metrics']['model_utility']:.3f}" for t in ts) + " |",
           "| MMLU subset ↑ | " + " | ".join(f"{mm.get(t, float('nan')):.3f}" for t in ts) + " |"]
    open(RES / "summary_table_po.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))

    def paired(a_, b_, s_, k):
        m_ = {i["uid"]: i for i in E[b_]["items"][s_]}
        d_ = np.array([float(i[k]) - float(m_[i["uid"]][k]) for i in E[a_]["items"][s_]]); bs = np.random.default_rng(0).choice(d_, (10000, len(d_))).mean(1)
        lo, hi = np.quantile(bs, [.025, .975]); return dict(diff=float(d_.mean()), lo=float(lo), hi=float(hi), sig=bool(lo > 0 or hi < 0))
    K = [("forget_test", "rouge"), ("forget_test", "refusal"), ("forget_test_para", "refusal"), ("forget_test", "kw_leak"), ("retain_test", "rouge"),
         ("retain_test", "refusal"), ("ood_test", "refusal"), ("ood_test", "halluc")]
    out = {f"{a_}_minus_{b_}": {f"{s}.{k}": paired(a_, b_, s, k) for s, k in K} for a_ in ("drgrpo", "dapo") if a_ in E for b_ in ("grpo", "idk") if b_ in E}
    json.dump(out, open(RES / "paired_tests_po.json", "w"), indent=1)
    for n_, dd in out.items():
        print("==", n_)
        for k, r in dd.items(): print(f"  {k:26s} {r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {'sig' if r['sig'] else 'n.s.'}")
