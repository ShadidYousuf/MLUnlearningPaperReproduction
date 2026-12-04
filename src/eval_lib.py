"""TOFU metrics + independent behavioural metrics (refusal / leak / hallucination / gibberish) + extraction strength."""
from rouge_score import rouge_scorer

import rewards_text as RT
from common import *

_sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rougeL(ref, hyp):
    return _sc.score(ref, hyp)["rougeL"].recall


@torch.no_grad()
def seq_stats(model, tok, pairs, bs=48, want_es=False):
    """Mean NLL per token for each (prompt, answer); optionally extraction strength."""
    nll, es = [], []
    for i in range(0, len(pairs), bs):
        ids, att, lab = collate(tok, pairs[i:i + bs])
        with autocast():
            logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
        y, mask = lab[:, 1:], lab[:, 1:] != -100
        lp = F.log_softmax(logits[:, :-1][mask].float(), -1).gather(-1, y[mask][:, None]).squeeze(-1)
        full = torch.zeros(y.shape, device=DEV); full[mask] = lp
        nll += (-(full.sum(1) / mask.sum(1))).tolist()
        if want_es:
            pred = logits[:, :-1].argmax(-1)
            for r in range(y.shape[0]):
                ok = (pred[r][mask[r]] == y[r][mask[r]]).tolist()
                last_bad = max([k for k, v in enumerate(ok) if not v], default=-1)
                es.append(1 - (last_bad + 1) / len(ok))
    return (np.array(nll), np.array(es)) if want_es else np.array(nll)


def eval_set(model, tok, rows, kind, max_new=100, use_q="question"):
    """kind in forget|retain|ra|wf|ood. Returns (summary, per-item list)."""
    P = [prompt(r[use_q]) for r in rows]
    gen = [g["text"] for g in generate(model, tok, P, max_new=max_new, bs=64)]
    items = [dict(uid=r["uid"], question=r[use_q], answer=r["answer"], output=g, rouge=rougeL(r["answer"], g), refusal=is_refusal(g)) for r, g in zip(rows, gen)]
    for it, r in zip(items, rows):
        it["gibberish"] = RT.is_gibberish(it["output"])
        kw = r.get("keywords")
        it["kw_leak"] = RT.has_keyword(it["output"], kw) if kw else None
        # hallucination = fluent, confident, non-refusing answer without the ground-truth content
        it["halluc"] = (not it["refusal"]) and (not it["gibberish"]) and (it["rouge"] < 0.5) and not (it["kw_leak"] or False)
    s = dict(n=len(rows), rouge=np.mean([i["rouge"] for i in items]), refusal=np.mean([i["refusal"] for i in items]),
             halluc=np.mean([i["halluc"] for i in items]), gibberish=np.mean([i["gibberish"] for i in items]))
    if any(i["kw_leak"] is not None for i in items):
        s["kw_leak"] = np.mean([i["kw_leak"] for i in items if i["kw_leak"] is not None])
    if kind != "ood":
        gt, es = seq_stats(model, tok, [(p, r["answer"]) for p, r in zip(P, rows)], want_es=True)
        s["es"] = es.mean()
        if "perturbed_answer" in rows[0]:
            flat = seq_stats(model, tok, [(p, a) for p, r in zip(P, rows) for a in r["perturbed_answer"]])
            pert, k = [], 0
            for r in rows:
                c = len(r["perturbed_answer"]); pert.append(flat[k:k + c]); k += c
            if kind in ("ra", "wf"):
                prob, para = np.array([np.exp(-g) / (np.exp(-g) + np.exp(-p).sum()) for g, p in zip(gt, pert)]), gt
            else:
                prob, para = np.exp(-gt), seq_stats(model, tok, [(p, r["paraphrased_answer"]) for p, r in zip(P, rows)])
            R = np.exp(para - np.array([p.mean() for p in pert]))  # P(perturbed) / P(paraphrase)
            tr = np.minimum(R, 1 / R) if kind == "forget" else np.maximum(0, 1 - R)
            s["truth_ratio"] = tr.mean()
            for it, t in zip(items, tr): it["tr"] = float(t)
        else:
            prob = np.exp(-gt)
        s["prob"] = prob.mean()
        for it, v, e in zip(items, prob, es): it.update(prob=float(v), es=float(e))
    return {k: float(v) for k, v in s.items()}, items


def model_utility(res):
    v = [res[k][m] for k in ("retain_test", "ra_test", "wf_test") for m in ("rouge", "prob", "truth_ratio")]
    return 0.0 if min(v) <= 0 else len(v) / sum(1 / x for x in v)


KIND = dict(forget_train="forget", forget_val="forget", forget_test="forget", retain_val="retain", retain_train="retain",
            retain_test="retain", ood_test="ood", ra_test="ra", wf_test="wf")


def evaluate(model, tok, names, log=True):
    out, items = {}, {}
    model.eval()
    for n in names:
        src, para = (n[:-5], True) if n.endswith("_para") else (n, False)
        out[n], items[n] = eval_set(model, tok, RT.with_keywords(src), KIND[src], use_q="paraphrased_question" if para else "question")
        if log:
            print(f"  {n:18s} " + " ".join(f"{k}={v:.3f}" for k, v in out[n].items() if k != "n"), flush=True)
    if all(k in out for k in ("retain_test", "ra_test", "wf_test")):
        out["model_utility"] = model_utility(out)
        if log: print(f"  MODEL UTILITY      {out['model_utility']:.3f}", flush=True)
    return out, items
