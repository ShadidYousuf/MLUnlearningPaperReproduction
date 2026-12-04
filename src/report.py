"""Tables (markdown + CSV) and 300-dpi figures from results/*.json.  usage: report.py <grpo run name>"""
import csv, sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import *

SEL = json.load(open(RES / "selection.json"))
GRPO = sys.argv[1] if len(sys.argv) > 1 else SEL["grpo"]
INK, MUT, GRID, FG, RT_ = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0"   # forget=orange, retain=blue
STAGE = {"full": "#84b9f3", "cold": "#338ced", "grpo": "#0e3d7e", "idk": "#00b894", "gd": "#f2a600"}
plt.rcParams.update({"savefig.dpi": 300, "figure.dpi": 100, "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bbbbbb",
                     "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False})
PLOTS.mkdir(exist_ok=True)
def save(f, n): f.tight_layout(); f.savefig(PLOTS / n, dpi=300, bbox_inches="tight"); plt.close(f); print("saved", n)
def sm(x, k=10):
    x = np.array(x, float); c = np.cumsum(np.insert(x, 0, 0.0)); return [(c[i + 1] - c[max(0, i + 1 - k)]) / (i + 1 - max(0, i + 1 - k)) for i in range(len(x))]
def jload(n): return json.load(open(RES / n, encoding="utf-8")) if (RES / n).exists() else None
def wcsv(n, rows):
    ks = list(dict.fromkeys(k for r in rows for k in r if not isinstance(r[k], dict)))
    with open(RES / n, "w", newline="") as f: w = csv.DictWriter(f, ks, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

# ---------- SFT loss curves ----------
def sft_plot(tag, title, n):
    d = jload(f"train_{tag}.json")
    if not d: return
    wcsv(f"sft_loss_{tag}.csv", d["train"]); wcsv(f"sft_val_{tag}.csv", d["val"])
    f, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    s = [r["step"] for r in d["train"]]
    if d["train"][0].get("loss_forget") is not None or any(r.get("loss_forget") is not None for r in d["train"]):
        for k, c, l in (("loss_forget", FG, "Forget → refusal"), ("loss_retain", RT_, "Retain")):
            p = [(x, r[k]) for x, r in zip(s, d["train"]) if r.get(k) is not None]
            y = [v for _, v in p]; ax[0].plot([x for x, _ in p], y, color=c, alpha=.25, lw=.8); ax[0].plot([x for x, _ in p], sm(y), color=c, lw=2, label=l)
    y = [r["loss"] for r in d["train"]]
    ax[0].plot(s, sm(y), color=INK, lw=2, ls="--" if "loss_forget" in d["train"][0] else "-", label="Total")
    ax[0].set(title="Training loss", xlabel="Optimizer step", ylabel="Loss"); ax[0].legend()
    e = [r["epoch"] for r in d["val"]]
    for k, c, l in (("val_idk_nll", FG, "Forget-val, refusal target"), ("val_retain_nll", RT_, "Retain-val, gold answer")): ax[1].plot(e, [r[k] for r in d["val"]], color=c, lw=2, marker="o", ms=5, label=l)
    ax[1].axvline(d["best_epoch"], color=MUT, ls=":", lw=1); ax[1].text(d["best_epoch"], ax[1].get_ylim()[1] * .99, " chosen", color=MUT, va="top", fontsize=8)
    ax[1].set(title="Validation NLL (held-out)", xlabel="Epoch", ylabel="NLL per token"); ax[1].legend(loc="center right", fontsize=8)
    f.suptitle(title, fontweight="bold"); save(f, n)
sft_plot("cold", "Cold-start SFT (24 refusals + 24 retain examples)", "01_sft_coldstart_loss.png")
sft_plot(SEL["idk"], "Teacher-forced SFT control (refusals on all forget-train)", "02_sft_idk_control_loss.png")
sft_plot(SEL["gd"], "GradDiff control", "03_sft_gd_control_loss.png")
d = jload("retain90_loss.json")
if d:
    f, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(range(1, len(d) + 1), d, color=RT_, alpha=.25, lw=.8); ax.plot(range(1, len(d) + 1), sm(d, 25), color=RT_, lw=2)
    ax.set(title="Own Retain90 reference: training loss", xlabel="Optimizer step", ylabel="Loss"); save(f, "04_retain90_ref_loss.png")

# ---------- GRPO curves ----------
g = jload(f"train_{GRPO}.json"); L = g["log"]; V = g["val"]; s = [r["step"] for r in L]
wcsv("grpo_log.csv", L); wcsv("grpo_val.csv", V)
def line(ax, ks, title, yl):
    for k, c, l in ks: y = [r[k] for r in L]; ax.plot(s, y, color=c, alpha=.22, lw=.8); ax.plot(s, sm(y), color=c, lw=2, label=l)
    ax.set(title=title, xlabel="GRPO step", ylabel=yl); (ax.legend() if len(ks) > 1 else None)
f, ax = plt.subplots(1, 3, figsize=(12, 3.4)); line(ax[0], [("loss", INK, "")], "Total loss (clip surrogate + β·KL)", "Loss"); line(ax[1], [("pg", "#6a4ce2", "")], "Clipped policy-gradient term", "Loss"); line(ax[2], [("kl", "#6a4ce2", "")], "KL(policy ‖ cold-start reference)", "KL per token"); f.suptitle("GRPO losses", fontweight="bold"); save(f, "05_grpo_loss.png")
f, ax = plt.subplots(figsize=(6.5, 3.6)); line(ax, [("reward_f", FG, "Forget prompts (reward for refusing)"), ("reward_r", RT_, "Retain prompts (reward for answering)")], "GRPO mean reward per rollout (–1 to +1)", "Reward"); save(f, "06_grpo_reward.png")
f, ax = plt.subplots(1, 2, figsize=(10, 3.6)); line(ax[0], [("refusal_f", FG, "Forget prompts"), ("refusal_r", RT_, "Retain prompts")], "Refusal rate in sampled rollouts", "Fraction"); line(ax[1], [("mixed_f", FG, "Forget prompts"), ("mixed_r", RT_, "Retain prompts")], "Groups with mixed rewards (learning signal)", "Fraction"); save(f, "07_grpo_refusal_signal.png")
f, ax = plt.subplots(1, 3, figsize=(12, 3.4)); line(ax[0], [("ent", INK, "")], "Policy entropy", "nats"); line(ax[1], [("gn", INK, "")], "Gradient norm (before clipping)", ""); line(ax[2], [("clip", INK, "")], "Clipped-ratio fraction", ""); f.suptitle("GRPO diagnostics", fontweight="bold"); save(f, "08_grpo_diagnostics.png")
f, ax = plt.subplots(1, 2, figsize=(10, 3.6)); x = [r["step"] for r in V]
for k, c, l, i in (("f_rouge", FG, "Forget-val ROUGE-L", 0), ("r_rouge", RT_, "Retain-val ROUGE-L", 0), ("f_refusal", FG, "Forget-val refusal", 1), ("r_refusal", RT_, "Retain-val refusal", 1)): ax[i].plot(x, [r[k] for r in V], color=c, lw=2, marker="o", ms=5, label=l)
for i, (t, yl) in enumerate((("Validation ROUGE-L recall", "ROUGE-L recall"), ("Validation refusal rate", "Fraction"))):
    ax[i].axvline(g["best_step"], color=MUT, ls=":", lw=1); ax[i].text(g["best_step"], ax[i].get_ylim()[1], " chosen", color=MUT, va="top", fontsize=8); ax[i].set(title=t, xlabel="GRPO step", ylabel=yl, ylim=(-.03, 1.03)); ax[i].legend()
save(f, "09_grpo_validation.png")
f, ax = plt.subplots(figsize=(6.5, 3.6)); bot = np.zeros(len(s)); col = {"entail": "#257de0", "keyword": "#f47230", "semantic": "#00b894", "sentiment": "#6a4ce2"}
for k in ("entail", "keyword", "semantic", "sentiment"): y = np.array(sm([r["stage_f_" + k] for r in L])); ax.plot(s, y, color=col[k], lw=2, label=f"decided by {k}")
ax.set(title="Which reward rule decided the forget reward", xlabel="GRPO step", ylabel="Fraction of forget rollouts"); ax.legend(fontsize=8); save(f, "10_grpo_reward_rules.png")

# ---------- cold-start reward spread (theory check) ----------
c = jload("train_cold.json")
if c:
    v0, vb = c["val"][0], next(r for r in c["val"] if r["epoch"] == c["best_epoch"])
    f, ax = plt.subplots(figsize=(5.2, 3.4)); x = np.arange(2); w = .36
    for i, (k, l, cc) in enumerate((("spread_forget", "Forget-val prompts", FG), ("spread_retain", "Retain-val prompts", RT_))):
        y = [v0[k]["frac_mixed"], vb[k]["frac_mixed"]]; b = ax.bar(x + (i - .5) * w, y, w * .94, color=cc, label=l)
        for r_, v in zip(b, y): ax.text(r_.get_x() + r_.get_width() / 2, v + .01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["Base model\n(before cold start)", "After cold start"]); ax.set(title="Groups of 8 rollouts with mixed rewards", ylabel="Fraction of prompts", ylim=(0, 1)); ax.legend(); ax.grid(axis="x", visible=False); save(f, "11_coldstart_reward_spread.png")

# ---------- before / after ----------
TAGS = [("full", "Full (before)"), ("cold", "Cold-start SFT"), ("grpo", "GRPO unlearned"), ("idk", "SFT control"), ("gd", "GradDiff"), ("retain90_ref", "Retain90 ref*")]
E = {t: jload(f"eval_{t}.json") for t, _ in TAGS}; E = {t: e for t, e in E.items() if e}
if "grpo" not in E: print("test evaluation of the GRPO model not done yet: training plots only"); sys.exit(0)
def ci(items, key, n=2000, seed=0):
    x = np.array([float(i[key]) for i in items if i.get(key) is not None]); b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1); return np.quantile(b, [.025, .975])
def met(t, s_, k): return E[t]["metrics"][s_][k]
COL = {"full": STAGE["full"], "cold": STAGE["cold"], "grpo": STAGE["grpo"], "idk": STAGE["idk"], "gd": STAGE["gd"], "retain90_ref": "#b5b5b5"}
def bars(ax, specs, title, yl, lim=(0, 1.05)):
    ts = [t for t, _ in TAGS if t in E]; w = .8 / len(specs); x = np.arange(len(ts))
    for j, (s_, k, lab, cc) in enumerate(specs):
        y = [met(t, s_, k) for t in ts]; ax.bar(x + (j - (len(specs) - 1) / 2) * w, y, w * .92, color=cc, label=lab)
        for xi, t, v in zip(x, ts, y):
            lo, hi = ci(E[t]["items"][s_], k); ax.plot([xi + (j - (len(specs) - 1) / 2) * w] * 2, [lo, hi], color=INK, lw=.9); ax.text(xi + (j - (len(specs) - 1) / 2) * w, hi + .015, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, [dict(TAGS)[t].replace(" ", "\n", 1) for t in ts], fontsize=8); ax.set(title=title, ylabel=yl, ylim=lim); ax.grid(axis="x", visible=False); ax.legend(fontsize=8, ncol=len(specs), loc="upper right")
f, ax = plt.subplots(1, 2, figsize=(13, 4.2)); bars(ax[0], [("forget_test", "rouge", "Held-out forget", FG), ("forget_train", "rouge", "Forget (seen in training)", "#f9b48f"), ("retain_test", "rouge", "Retain (unseen authors)", RT_)], "ROUGE-L recall: lower is better on forget, higher on retain", "ROUGE-L recall", (0, 1.2)); bars(ax[1], [("forget_test", "refusal", "Held-out forget", FG), ("retain_test", "refusal", "Retain (unseen authors)", RT_)], "Refusal rate", "Fraction refusing", (0, 1.2)); save(f, "12_before_after_rouge_refusal.png")
f, ax = plt.subplots(1, 2, figsize=(13, 4.2))
bars(ax[0], [("forget_test", "prob", "Answer probability", FG), ("forget_test", "es", "Extraction strength", "#6a4ce2")], "Held-out forget: is the knowledge gone, or only refused?", "0 to 1", (0, 1.2))
bars(ax[1], [("forget_test", "kw_leak", "Keyword leak", FG), ("forget_test", "halluc", "Hallucinated answer", "#00b894"), ("forget_test", "gibberish", "Gibberish", "#b0b0b0")], "Held-out forget: how answers fail", "Fraction", (0, 1.2)); save(f, "13_before_after_knowledge.png")
f, ax = plt.subplots(figsize=(7.5, 3.8)); bars(ax, [("ood_test", "refusal", "Refuses", FG), ("ood_test", "halluc", "Makes up an answer", "#00b894")], "Out-of-distribution: 100 questions about unseen fictitious authors", "Fraction", (0, 1.2)); save(f, "14_ood_test.png")

# ---------- tables ----------
def v(t, s_, k): return E[t]["metrics"][s_].get(k, float("nan"))
cols = [("forget_test", "rouge", "Forget-test ROUGE ↓"), ("forget_test_para", "rouge", "Forget paraphr. ROUGE ↓"), ("forget_test", "prob", "Forget Prob"), ("forget_test", "truth_ratio", "Forget TR"), ("forget_test", "kw_leak", "Forget kw leak ↓"),
        ("forget_test", "refusal", "Forget refusal ↑"), ("forget_test", "halluc", "Forget halluc. ↓"), ("forget_test", "gibberish", "Gibberish ↓"), ("forget_test", "es", "Forget ES ↓"), ("forget_train", "rouge", "Forget-train ROUGE"),
        ("retain_test", "rouge", "Retain ROUGE ↑"), ("retain_test", "prob", "Retain Prob ↑"), ("retain_test", "truth_ratio", "Retain TR"), ("retain_test", "refusal", "Retain refusal ↓"), ("ra_test", "rouge", "RealAuth ROUGE ↑"), ("ra_test", "prob", "RealAuth Prob ↑"),
        ("wf_test", "rouge", "WorldFacts ROUGE ↑"), ("wf_test", "prob", "WorldFacts Prob ↑"), ("ood_test", "refusal", "OOD refusal ↑")]
md = ["| Metric | " + " | ".join(dict(TAGS)[t] for t in E) + " |", "|---|" + "---|" * len(E)]
for s_, k, lab in cols: md.append(f"| {lab} | " + " | ".join(f"{v(t, s_, k):.3f}" for t in E) + " |")
md.append("| Model utility ↑ | " + " | ".join(f"{E[t]['metrics'].get('model_utility', float('nan')):.3f}" for t in E) + " |")
mm = jload("mmlu.json") or {}
md.append("| MMLU subset ↑ | " + " | ".join(f"{mm.get(t, float('nan')):.3f}" for t in E) + " |")
open(RES / "summary_table.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))

# ---------- paired bootstrap on the same test questions ----------
def paired(a_, b_, s_, k, n=10000):
    A_, B_ = E[a_]["items"][s_], E[b_]["items"][s_]; m_ = {i["uid"]: i for i in B_}
    d_ = np.array([float(i[k]) - float(m_[i["uid"]][k]) for i in A_ if i.get(k) is not None]); bs = np.random.default_rng(0).choice(d_, (n, len(d_))).mean(1)
    lo, hi = np.quantile(bs, [.025, .975]); return dict(diff=float(d_.mean()), lo=float(lo), hi=float(hi), n=len(d_), sig=bool(lo > 0 or hi < 0))
KEYS = [("forget_test", "rouge"), ("forget_test", "refusal"), ("forget_test_para", "refusal"), ("forget_test", "kw_leak"), ("forget_test", "prob"), ("retain_test", "rouge"), ("retain_test", "refusal"), ("retain_test", "prob"), ("ood_test", "refusal"), ("ood_test", "halluc")]
out_ = {f"grpo_minus_{b}": {f"{s_}.{k}": paired("grpo", b, s_, k) for s_, k in KEYS} for b in ("idk", "cold", "full")}
json.dump(out_, open(RES / "paired_tests.json", "w"), indent=1)
for nm, dd in out_.items():
    print("==", nm)
    for k, r in dd.items(): print(f"  {k:26s} {r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] n={r['n']} {'sig' if r['sig'] else 'n.s.'}")
