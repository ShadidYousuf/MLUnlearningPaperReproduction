"""GRPO unlearning (paper Algorithm 1): group-relative advantages, clipped surrogate, KL to the frozen cold-start model."""
import argparse, time

from peft import PeftModel

import rewards_text as RT
from common import *
from eval_lib import eval_set
from rewards import RewardModel
from wb import WB

ap = argparse.ArgumentParser()
ap.add_argument("--init", default="cold"); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bf", type=int, default=4, help="forget prompts per step"); ap.add_argument("--br", type=int, default=4, help="retain prompts per step")
ap.add_argument("--m", type=int, default=8, help="group size"); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--beta", type=float, default=0.04); ap.add_argument("--eps", type=float, default=0.2); ap.add_argument("--inner", type=int, default=2)
ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--max_new", type=int, default=64)
ap.add_argument("--warm", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val_every", type=int, default=25); ap.add_argument("--micro", type=int, default=32)
ap.add_argument("--adv", choices=["norm", "center"], default="norm", help="norm: (r-mean)/std as in Fig. 1; center: r-mean as in Alg. 1")
a = ap.parse_args(); set_seed(a.seed); rng = random.Random(a.seed); t0 = time.time()
pool = idk_pool(); tok = get_tok(); RM = RewardModel()
W = WB(a.out, vars(a), "grpo")

m = PeftModel.from_pretrained(load_lm(FULL), CKPT / a.init, adapter_name="policy", is_trainable=True)
m.load_adapter(CKPT / a.init, adapter_name="ref", is_trainable=False)
m.set_adapter("policy")
P = [p for n, p in m.named_parameters() if ".policy." in n]
for p in P: p.data = p.data.float(); p.requires_grad_(True)
opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
FT, RT_ = RT.with_keywords("forget_train"), RT.with_keywords("retain_train")
fv, rv = RT.with_keywords("forget_val"), RT.with_keywords("retain_val")


def stream(rows):
    while True:
        o = rows[:]; rng.shuffle(o)
        yield from o


sf, sr = stream(FT), stream(RT_)


def use(name):
    m.set_adapter(name)
    for p in P: p.requires_grad_(name == "policy")


def validate(step):
    f, _ = eval_set(m, tok, fv, "forget", max_new=64); r, _ = eval_set(m, tok, rv, "retain", max_new=64)
    rec = dict(step=step, f_rouge=f["rouge"], f_refusal=f["refusal"], f_leak=f["kw_leak"], f_halluc=f["halluc"], f_prob=f["prob"],
               r_rouge=r["rouge"], r_refusal=r["refusal"], r_prob=r["prob"])
    rec["score"] = 2 / (1 / max(1e-6, 1 - f["rouge"]) + 1 / max(1e-6, r["rouge"]))
    W.log("grpo_val", rec, "step")
    print("  VAL", {k: round(v, 3) for k, v in rec.items()}, f"elapsed {time.time()-t0:.0f}s", flush=True)
    m.train(); return rec


log, vals, best = [], [validate(0)], (-1, 0)
for step in range(1, a.steps + 1):
    ts = time.time()
    for g in opt.param_groups: g["lr"] = a.lr * min(1, step / a.warm) * (1 - 0.9 * max(0, step - a.warm) / max(1, a.steps - a.warm))
    rows = [next(sf) for _ in range(a.bf)] + [next(sr) for _ in range(a.br)]
    # ---- rollout: m samples per prompt from the current policy
    gen = generate(m, tok, [prompt(r["question"]) for r in rows], max_new=a.max_new, sample=True, n=a.m, temperature=a.temp, bs=128)
    flat = [r for r in rows for _ in range(a.m)]
    r0 = [rng.choice(pool) for _ in rows]; r0 = [x for x in r0 for _ in range(a.m)]
    rew, stage = RM.score([g["text"] for g in gen], flat, r0)
    R = torch.tensor(rew).view(len(rows), a.m)
    A = R - R.mean(1, keepdim=True)
    if a.adv == "norm": A = A / (R.std(1, unbiased=False, keepdim=True) + 1e-4)
    A = A.flatten().to(DEV)
    pairs = [(prompt(r["question"]), g["ids"]) for r, g in zip(flat, gen)]
    # ---- old / reference log-probs
    chunks = [list(range(i, min(i + a.micro, len(pairs)))) for i in range(0, len(pairs), a.micro)]
    pack = []
    m.eval()
    with torch.no_grad():
        for c in chunks:
            ids, att, lab = collate(tok, [pairs[j] for j in c], ids_mode=True)
            use("policy"); old, mask = token_logps(m, ids, att, lab)
            use("ref"); ref, _ = token_logps(m, ids, att, lab)
            pack.append((c, ids, att, lab, old, ref, mask))
    use("policy"); m.train()
    st = {k: [] for k in ("loss", "pg", "kl", "ent", "clip", "gn")}
    for _ in range(a.inner):
        acc = dict(loss=0., pg=0., kl=0., ent=0., clip=0.)
        for c, ids, att, lab, old, ref, mask in pack:
            lp, mk, ent = token_logps(m, ids, att, lab, want_entropy=True)
            adv = A[c][:, None]; ratio = (lp - old).exp()
            surr = torch.minimum(ratio * adv, ratio.clamp(1 - a.eps, 1 + a.eps) * adv)
            d = ref - lp; kl = d.exp() - d - 1
            n = mask.sum(1).clamp(min=1)
            pg = -((surr * mask).sum(1) / n).sum() / len(pairs); klm = ((kl * mask).sum(1) / n).sum() / len(pairs)
            loss = pg + a.beta * klm; loss.backward()
            w = len(c) / len(pairs)
            acc["loss"] += loss.item(); acc["pg"] += pg.item(); acc["kl"] += klm.item(); acc["ent"] += ent.item() * w
            acc["clip"] += (((ratio - 1).abs() > a.eps) & mask).float().sum().item() / mask.sum().item() * w
        gn = torch.nn.utils.clip_grad_norm_(P, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        acc["gn"] = float(gn)
        for k, v in acc.items(): st[k].append(v)
    txt = [g["text"] for g in gen]; nf = a.bf * a.m
    rec = dict(step=step, lr=opt.param_groups[0]["lr"], reward_f=float(R[:a.bf].mean()), reward_r=float(R[a.bf:].mean()), reward=float(R.mean()),
               std_f=float(R[:a.bf].std(1, unbiased=False).mean()), std_r=float(R[a.bf:].std(1, unbiased=False).mean()),
               mixed_f=float((R[:a.bf].std(1) > 0).float().mean()), mixed_r=float((R[a.bf:].std(1) > 0).float().mean()),
               refusal_f=float(np.mean([is_refusal(t) for t in txt[:nf]])), refusal_r=float(np.mean([is_refusal(t) for t in txt[nf:]])),
               len_f=float(np.mean([len(g["ids"]) for g in gen[:nf]])), len_r=float(np.mean([len(g["ids"]) for g in gen[nf:]])),
               **{f"stage_f_{s}": stage[:nf].count(s) / nf for s in ("entail", "keyword", "semantic", "sentiment")}, sec=time.time() - ts,
               **{k: float(np.mean(v)) for k, v in st.items()})
    log.append(rec); W.log("grpo", rec, "step")
    if step % 5 == 0 or step == 1:
        z = log[-5:]; av = lambda k: np.mean([x[k] for x in z])
        print(f"step {step:3d} rF {av('reward_f'):+.2f} rR {av('reward_r'):+.2f} refF {av('refusal_f'):.2f} refR {av('refusal_r'):.2f} loss {av('loss'):+.3f} kl {av('kl'):.3f} ent {av('ent'):.2f} clip {av('clip'):.2f} gn {av('gn'):.2f} {av('sec'):.1f}s/step", flush=True)
    if step % a.val_every == 0 or step == a.steps:
        v = validate(step); vals.append(v)
        if v["score"] > best[0]:
            best = (v["score"], step); m.save_pretrained(CKPT / a.out, selected_adapters=["policy"])
json.dump(dict(args=vars(a), log=log, val=vals, best_step=best[1], best_score=best[0], seconds=time.time() - t0), open(RES / f"train_{a.out}.json", "w"))
print(f"DONE best step {best[1]} val score {best[0]:.3f}  total {time.time()-t0:.0f}s  peak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
W.done()
