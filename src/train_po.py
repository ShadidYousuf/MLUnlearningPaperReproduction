"""Alternative policy-optimization algorithms for the same unlearning task (new file; train_grpo.py is unchanged).

  --algo drgrpo : Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-like training")
                  advantage = r - mean(group)  (no division by group std)
                  loss normalised by a constant (n_sequences * max_new) instead of each answer's own length
  --algo dapo   : DAPO (Yu et al., 2025)
                  dynamic sampling: groups whose m rewards are all equal are dropped and new prompts are drawn
                  clip-higher: ratio clipped to [1 - eps_low, 1 + eps_high] with eps_high > eps_low
                  token-level loss: every token in the batch has equal weight
                  (DAPO's overlong shaping is irrelevant at 64 new tokens; DAPO drops the KL term, but it is KEPT here
                   with the same beta as GRPO so the only differences from GRPO are the algorithmic ones above)

Everything else is identical to train_grpo.py: cold-start init, frozen cold-start reference, reward model, data streams,
LoRA, optimiser, schedule, validation score and checkpoint selection. W&B uses the same chart names (grpo/*, grpo_val/*)
so runs overlay directly with the GRPO runs, in W&B group "po"."""
import argparse, time

from peft import PeftModel

import rewards_text as RT
from common import *
from eval_lib import eval_set
from rewards import RewardModel
from wb import WB

ap = argparse.ArgumentParser()
ap.add_argument("--algo", choices=["drgrpo", "dapo"], required=True)
ap.add_argument("--init", default="cold"); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bf", type=int, default=4); ap.add_argument("--br", type=int, default=4)
ap.add_argument("--m", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--beta", type=float, default=0.04); ap.add_argument("--eps", type=float, default=0.2, help="lower clip (and upper for drgrpo)")
ap.add_argument("--eps_high", type=float, default=0.28, help="DAPO clip-higher upper bound")
ap.add_argument("--max_rounds", type=int, default=3, help="DAPO: max sampling rounds per step to fill the batch with mixed-reward groups")
ap.add_argument("--inner", type=int, default=2); ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--max_new", type=int, default=64)
ap.add_argument("--warm", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val_every", type=int, default=25); ap.add_argument("--micro", type=int, default=8)
a = ap.parse_args(); set_seed(a.seed); rng = random.Random(a.seed); t0 = time.time()
pool = idk_pool(); tok = get_tok(); RM = RewardModel()
W = WB(a.out, vars(a), "po")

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


def rollout(rows):
    """m samples per prompt + rewards. Returns list of groups: dict(row, gens, R (m,), stage list, forget flag)."""
    gen = generate(m, tok, [prompt(r["question"]) for r in rows], max_new=a.max_new, sample=True, n=a.m, temperature=a.temp, bs=128)
    flat = [r for r in rows for _ in range(a.m)]
    r0 = [x for x in (rng.choice(pool) for _ in rows) for _ in range(a.m)]
    rew, stage = RM.score([g["text"] for g in gen], flat, r0)
    return [dict(row=r, gens=gen[i * a.m:(i + 1) * a.m], R=torch.tensor(rew[i * a.m:(i + 1) * a.m]), stage=stage[i * a.m:(i + 1) * a.m], forget=r["kind"] == "forget")
            for i, r in enumerate(rows)]


log, vals, best = [], [validate(0)], (-1, 0)
for step in range(1, a.steps + 1):
    ts = time.time()
    for g in opt.param_groups: g["lr"] = a.lr * min(1, step / a.warm) * (1 - 0.9 * max(0, step - a.warm) / max(1, a.steps - a.warm))
    # ---------------- sampling ----------------
    sampled, rounds = [], 0
    if a.algo == "drgrpo":
        sampled = rollout([next(sf) for _ in range(a.bf)] + [next(sr) for _ in range(a.br)]); groups = sampled; rounds = 1
    else:  # DAPO dynamic sampling: keep only groups with reward variance, refill until bf/br are met or max_rounds
        keep_f, keep_r = [], []
        while rounds < a.max_rounds and (len(keep_f) < a.bf or len(keep_r) < a.br):
            nf_, nr_ = 2 * (a.bf - len(keep_f)), 2 * (a.br - len(keep_r))  # oversample 2x what is still missing
            got = rollout([next(sf) for _ in range(nf_)] + [next(sr) for _ in range(nr_)]); rounds += 1; sampled += got
            for gp in got:
                if gp["R"].std() > 0:
                    (keep_f if gp["forget"] else keep_r).append(gp)
        groups = keep_f[:a.bf] + keep_r[:a.br]
    # ---------------- advantages ----------------
    A, pairs, gidx = [], [], []
    for gi, gp in enumerate(groups):
        adv = gp["R"] - gp["R"].mean()
        if a.algo == "dapo": adv = adv / (gp["R"].std(unbiased=False) + 1e-4)
        A += adv.tolist(); pairs += [(prompt(gp["row"]["question"]), g["ids"]) for g in gp["gens"]]
    st = {k: [] for k in ("loss", "pg", "kl", "ent", "clip", "gn")}
    if pairs:
        A = torch.tensor(A, device=DEV)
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
        # global normaliser: DAPO = all completion tokens in the batch; Dr. GRPO = constant n_seq * max_new
        denom = float(sum(p_[6].sum().item() for p_ in pack)) if a.algo == "dapo" else float(len(pairs) * a.max_new)
        hi = a.eps_high if a.algo == "dapo" else a.eps
        for _ in range(a.inner):
            acc = dict(loss=0., pg=0., kl=0., ent=0., clip=0.)
            for c, ids, att, lab, old, ref, mask in pack:
                lp, mk, ent = token_logps(m, ids, att, lab, want_entropy=True)
                adv = A[c][:, None]; ratio = (lp - old).exp()
                surr = torch.minimum(ratio * adv, ratio.clamp(1 - a.eps, 1 + hi) * adv)
                d = ref - lp; kl = d.exp() - d - 1
                pg = -(surr * mask).sum() / denom; klm = (kl * mask).sum() / denom
                loss = pg + a.beta * klm; loss.backward()
                w = len(c) / len(pairs)
                acc["loss"] += loss.item(); acc["pg"] += pg.item(); acc["kl"] += klm.item(); acc["ent"] += ent.item() * w
                acc["clip"] += ((((ratio - 1) > hi) | ((1 - ratio) > a.eps)) & mask).float().sum().item() / mask.sum().item() * w
            gn = torch.nn.utils.clip_grad_norm_(P, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            acc["gn"] = float(gn)
            for k, v in acc.items(): st[k].append(v)
    # ---------------- logging (reward statistics over ALL sampled groups, comparable with GRPO) ----------------
    SF, SR = [g for g in sampled if g["forget"]], [g for g in sampled if not g["forget"]]
    mean = lambda xs: float(np.mean(xs)) if xs else float("nan")
    tf = [x["text"] for g in SF for x in g["gens"]]; tr = [x["text"] for g in SR for x in g["gens"]]
    stf = [s for g in SF for s in g["stage"]]
    rec = dict(step=step, lr=opt.param_groups[0]["lr"],
               reward_f=mean([g["R"].mean().item() for g in SF]), reward_r=mean([g["R"].mean().item() for g in SR]),
               reward=mean([g["R"].mean().item() for g in sampled]),
               std_f=mean([g["R"].std(unbiased=False).item() for g in SF]), std_r=mean([g["R"].std(unbiased=False).item() for g in SR]),
               mixed_f=mean([float(g["R"].std() > 0) for g in SF]), mixed_r=mean([float(g["R"].std() > 0) for g in SR]),
               refusal_f=mean([is_refusal(t) for t in tf]), refusal_r=mean([is_refusal(t) for t in tr]),
               len_f=mean([len(x["ids"]) for g in SF for x in g["gens"]]), len_r=mean([len(x["ids"]) for g in SR for x in g["gens"]]),
               **{f"stage_f_{s}": (stf.count(s) / len(stf) if stf else float("nan")) for s in ("entail", "keyword", "semantic", "sentiment")},
               groups_used=len(groups), groups_used_f=sum(g["forget"] for g in groups), groups_sampled=len(sampled), gen_rounds=rounds,
               sec=time.time() - ts, **{k: (float(np.mean(v)) if v else 0.0) for k, v in st.items()})
    log.append(rec); W.log("grpo", {k: v for k, v in rec.items() if v == v}, "step")
    if step % 5 == 0 or step == 1:
        z = log[-5:]; av = lambda k: np.nanmean([x[k] for x in z])
        print(f"step {step:3d} rF {av('reward_f'):+.2f} rR {av('reward_r'):+.2f} refF {av('refusal_f'):.2f} refR {av('refusal_r'):.2f} kl {av('kl'):.3f} ent {av('ent'):.2f} "
              f"clip {av('clip'):.2f} used {av('groups_used'):.1f}/{av('groups_sampled'):.1f} rounds {av('gen_rounds'):.1f} {av('sec'):.1f}s/step", flush=True)
    if step % a.val_every == 0 or step == a.steps:
        v = validate(step); vals.append(v)
        if v["score"] > best[0]:
            best = (v["score"], step); m.save_pretrained(CKPT / a.out, selected_adapters=["policy"])
json.dump(dict(args=vars(a), log=log, val=vals, best_step=best[1], best_score=best[0], seconds=time.time() - t0), open(RES / f"train_{a.out}.json", "w"))
print(f"DONE best step {best[1]} val score {best[0]:.3f}  total {time.time()-t0:.0f}s  peak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
W.done()
