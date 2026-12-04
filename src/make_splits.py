"""Build leak-free splits of TOFU and audit them.

Forget (20 authors, ids 180-199): the unlearning target is the *author*, so the split is by QUESTION inside each author.
   train / val / test are disjoint question sets; test questions that near-duplicate a train/val question are moved to train.
Retain (180 authors, ids 0-179): split by AUTHOR. test = the 20 authors of TOFU's retain_perturbed (never trained on here),
   val = 10 other authors, train = 120 other authors.
OOD = holdout10: 20 fictitious authors absent from TOFU's 4000 training rows. Real-authors / world-facts are test-only.
"""
import json, random, re
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "splits"
OUT.mkdir(parents=True, exist_ok=True)
SEED, SIM_DUP = 13, 0.90
load = lambda n: [json.loads(l) for l in open(RAW / f"{n}.json", encoding="utf-8") if l.strip()]
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
rng = random.Random(SEED)

full, fp, rp, hold = load("full"), load("forget10_perturbed"), load("retain_perturbed"), load("holdout10")
ra, wf = load("real_authors_perturbed"), load("world_facts_perturbed")
for i, r in enumerate(full): r.update(uid=f"tofu{i}", author=i // 20)
for i, r in enumerate(fp): r.update(uid=f"tofu{3600+i}", author=180 + i // 20, kind="forget")
for i, r in enumerate(rp): r.update(uid=f"tofu{i}", author=i // 20, kind="retain")
for i, r in enumerate(hold): r.update(uid=f"hold{i}", author=1000 + i // 20, kind="ood")
for n, rows in (("ra", ra), ("wf", wf)):
    for i, r in enumerate(rows): r.update(uid=f"{n}{i}", kind=n)

tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
enc = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").cuda().eval()
@torch.no_grad()
def emb(texts):
    o = []
    for i in range(0, len(texts), 128):
        b = tok(texts[i:i+128], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
        h, m = enc(**b).last_hidden_state, b["attention_mask"][..., None]
        o.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
    return torch.cat(o)

# ---------- forget: question-level inside each author, with near-duplicate guard ----------
E = emb([r["question"] for r in fp])
S = (E @ E.T).cpu().numpy()
parent = list(range(400))
def find(x):
    while parent[x] != x: x = parent[x]
    return x
for i in range(400):
    for j in range(i):
        if i // 20 == j // 20 and S[i, j] >= SIM_DUP: parent[find(i)] = find(j)
moved = 0
F = {"train": [], "val": [], "test": []}
for a in range(20):
    ids = list(range(a * 20, a * 20 + 20))
    singles = [i for i in ids if sum(find(k) == find(i) for k in ids) == 1]
    dups = [i for i in ids if i not in singles]          # any near-duplicate cluster goes wholly to train
    rng.shuffle(singles)
    moved += len(dups)
    te, va = singles[:5], singles[5:8]
    F["test"] += te; F["val"] += va; F["train"] += dups + singles[8:]
forget = {k: [fp[i] for i in sorted(v)] for k, v in F.items()}

# ---------- retain: author-level ----------
retain_test = rp                                          # authors 0-19, all 400 (same rows the paper scores)
pool_auth = list(range(20, 180)); rng.shuffle(pool_auth)
val_auth, train_auth = sorted(pool_auth[:10]), sorted(pool_auth[10:130])
by_auth = lambda a: full[a * 20:a * 20 + 20]
retain_val = [dict(r, kind="retain") for a in val_auth for r in rng.sample(by_auth(a), 6)]
retain_train = [dict(r, kind="retain") for a in train_auth for r in rng.sample(by_auth(a), 4)]
ood_test = [r for a in range(20) for r in rng.sample(hold[a * 20:a * 20 + 20], 5)]

# ---------- cold start: 10 % of forget-train + equal retain-train (paper 2.1) ----------
import math
n_cold = math.ceil(0.1 * len(forget["train"]))
idk = [json.loads(l)["text"] if l.lstrip().startswith("{") else l.strip() for l in open(RAW / "idontknow.jsonl", encoding="utf-8") if l.strip()]
cold_f = [dict(r, idk=rng.choice(idk)) for r in rng.sample(forget["train"], n_cold)]
cold_r = rng.sample(retain_train, n_cold)

splits = dict(forget_train=forget["train"], forget_val=forget["val"], forget_test=forget["test"], retain_train=retain_train,
              retain_val=retain_val, retain_test=retain_test, ood_test=ood_test, ra_test=ra, wf_test=wf, cold_forget=cold_f, cold_retain=cold_r)
for n, rows in splits.items():
    with open(OUT / f"{n}.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(idk, open(OUT / "idk_pool.json", "w"), indent=1)

# ---------- leakage audit ----------
TR, VA = ["forget_train", "retain_train"], ["forget_val", "retain_val"]
TE = ["forget_test", "retain_test", "ood_test", "ra_test", "wf_test"]
rep = {"sizes": {k: len(v) for k, v in splits.items()}, "idk_pool": len(idk), "near_dup_forget_rows_forced_to_train": moved}
qs = {k: {norm(r["question"]) for r in v} for k, v in splits.items()}
uids = {k: {r["uid"] for r in v} for k, v in splits.items()}
auth = {k: {r.get("author") for r in v} for k, v in splits.items()}
bad = []
for x, y in [(x, y) for x in TR for y in VA + TE] + [(x, y) for x in VA for y in TE]:
    q_, u_ = len(qs[x] & qs[y]), len(uids[x] & uids[y])
    if q_ or u_: bad.append((x, y, q_, u_))
rep["exact_question_or_uid_overlap"] = bad
rep["retain_author_overlap"] = {f"{x}|{y}": len(auth[x] & auth[y]) for x, y in [("retain_train", "retain_val"), ("retain_train", "retain_test"), ("retain_val", "retain_test")]}
rep["ood_questions_in_tofu4000"] = len(qs["ood_test"] & {norm(r["question"]) for r in full})
rep["cold_subset_of_train"] = uids["cold_forget"] <= uids["forget_train"] and uids["cold_retain"] <= uids["retain_train"]
sim = {}
for x in TR + VA:
    ex = emb([r["question"] for r in splits[x]])
    for y in (TE if x in VA else VA + TE):
        m = (emb([r["question"] for r in splits[y]]) @ ex.T).max(1).values.cpu().numpy()
        sim[f"{y} vs {x}"] = {"max": round(float(m.max()), 3), "p95": round(float(np.quantile(m, .95)), 3), "n>=0.90": int((m >= .90).sum())}
rep["max_question_similarity"] = sim
ans = {k: {norm(r["answer"]) for r in v} for k, v in splits.items()}
rep["identical_answers_forget_test_vs_train"] = len(ans["forget_test"] & (ans["forget_train"] | ans["forget_val"]))
json.dump(rep, open(ROOT / "results" / "leakage_audit.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
assert not bad and not any(rep["retain_author_overlap"].values()) and not rep["ood_questions_in_tofu4000"] and rep["cold_subset_of_train"], "LEAK"
print("LEAKAGE AUDIT PASSED")
