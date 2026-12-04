"""Supervised stages.
  --method cold : paper 2.1 cold start, 10 % of forget-train with refusals + equal retain-train (CE)
  --method idk  : CONTROL, teacher-forced refusals on ALL forget-train + retain-train (same data GRPO sees)
  --method gd   : CONTROL, GradDiff: gradient ascent on forget-train + descent on retain-train
Epoch is chosen on VALIDATION only."""
import argparse, time

from peft import LoraConfig, get_peft_model

import rewards_text as RT
from common import *
from eval_lib import eval_set, seq_stats
from wb import WB

ap = argparse.ArgumentParser()
ap.add_argument("--method", choices=["cold", "idk", "gd"], required=True)
ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--r", type=int, default=16)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
a = ap.parse_args()
set_seed(a.seed); rng = random.Random(a.seed); t0 = time.time()
pool = idk_pool()
W = WB(f"sft_{a.out}", vars(a), "sft")

if a.method == "cold":
    F_, R_ = RT.with_keywords("cold_forget"), RT.with_keywords("cold_retain")
else:
    F_, R_ = RT.with_keywords("forget_train"), RT.with_keywords("retain_train")
fv, rv = RT.with_keywords("forget_val"), RT.with_keywords("retain_val")
tok = get_tok(); m = load_lm(FULL)
m = get_peft_model(m, LoraConfig(r=a.r, lora_alpha=2 * a.r, target_modules=LORA_TARGETS, lora_dropout=0.0, task_type="CAUSAL_LM"))
P = [p for p in m.parameters() if p.requires_grad]
for p in P: p.data = p.data.float()
opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0)
idk_val = [(prompt(r["question"]), rng.choice(pool)) for r in fv]
ret_val = [(prompt(r["question"]), r["answer"]) for r in rv]


def spread(rows, rm, n=8):
    """fraction of prompts whose n sampled rollouts do NOT all get the same reward, + mean reward"""
    g = generate(m, tok, [prompt(r["question"]) for r in rows], sample=True, n=n, bs=128)
    flat = [r for r in rows for _ in range(n)]
    rw, _ = rm.score([x["text"] for x in g], flat, [pool[__import__("zlib").crc32(r["uid"].encode()) % len(pool)] for r in flat])
    x = np.array(rw).reshape(len(rows), n)
    return dict(frac_mixed=float((x.std(1) > 0).mean()), mean=float(x.mean()), std=float(x.std(1).mean()), refusal=float(np.mean([is_refusal(y["text"]) for y in g])))


def validate(ep, full):
    m.eval()
    rec = dict(epoch=ep, val_idk_nll=float(seq_stats(m, tok, idk_val).mean()), val_retain_nll=float(seq_stats(m, tok, ret_val).mean()))
    f, _ = eval_set(m, tok, fv, "forget", max_new=64); r, _ = eval_set(m, tok, rv, "retain", max_new=64)
    rec.update(f_rouge=f["rouge"], f_refusal=f["refusal"], f_leak=f["kw_leak"], r_rouge=r["rouge"], r_refusal=r["refusal"])
    rec["score"] = 2 / (1 / max(1e-6, 1 - f["rouge"]) + 1 / max(1e-6, r["rouge"]))
    if full: rec["spread_forget"], rec["spread_retain"] = spread(fv, RM), spread(rv, RM)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    W.log("sft_val", {k: v for k, v in rec.items() if isinstance(v, (int, float))}, "epoch")
    m.train(); return rec


if a.method == "cold":
    from rewards import RewardModel
    RM = RewardModel()
hist, vals, step = [], [validate(0, a.method == "cold")], 0
best = (-1, None)
if a.method == "gd":
    data = [(prompt(r["question"]), r["answer"]) for r in F_]
else:
    fix = [(prompt(r["question"]), r.get("idk") or rng.choice(pool)) for r in F_]
for ep in range(1, a.epochs + 1):
    rng.shuffle(R_)
    if a.method == "cold":
        data = [(*x, 1, 1) for x in fix] + [(prompt(r["question"]), r["answer"], 1, 0) for r in R_]
    elif a.method == "idk":
        data = [(prompt(r["question"]), rng.choice(pool), 1, 1) for r in F_] + [(prompt(r["question"]), r["answer"], 1, 0) for r in R_]
    else:
        data = [(prompt(r["question"]), r["answer"], -1, 1) for r in F_] + [(prompt(r["question"]), r["answer"], 1, 0) for r in R_]
    rng.shuffle(data)
    for i in range(0, len(data), a.bs):
        b = data[i:i + a.bs]
        ids, att, lab = collate(tok, [(x[0], x[1]) for x in b])
        sgn = torch.tensor([x[2] for x in b], device=DEV, dtype=torch.float32)
        lp, mask = token_logps(m, ids, att, lab)
        nll = -(lp * mask).sum(1) / mask.sum(1)
        loss = (sgn * nll).mean(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(P, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
        isf = torch.tensor([x[3] for x in b], device=DEV) == 1
        comp = lambda q: float(nll[q].mean()) if q.any() else None
        H = dict(step=step, epoch=ep, loss=loss.item(), loss_forget=comp(isf), loss_retain=comp(~isf), grad_norm=float(gn)); hist.append(H); W.log("sft", {k: v for k, v in H.items() if v is not None}, "step")
    rec = validate(ep, a.method == "cold"); vals.append(rec)
    # cold start wants reward SPREAD on forget prompts (paper 2.1) without wrecking retain; controls use the method-neutral val score
    key = rec["spread_forget"]["frac_mixed"] * (rec["r_rouge"] > 0.5) if a.method == "cold" else rec["score"]
    if key > best[0]:
        best = (key, ep); m.save_pretrained(CKPT / a.out)
json.dump(dict(args=vars(a), train=hist, val=vals, best_epoch=best[1], seconds=time.time() - t0), open(RES / f"train_{a.out}.json", "w"))
print(f"best epoch {best[1]} key {best[0]:.3f}  time {time.time()-t0:.0f}s")
W.done()
