"""Zero-shot LLM keyword extraction K(q, a) (paper 2.2) with a local Qwen2.5-3B-Instruct; cached to data/splits/keywords.json."""
import time

import rewards_text as RT
from common import *

SYS = "You extract the minimal set of keywords that carry the factual content of an answer. Return only a comma-separated list, no explanations."
FEW = [("To which community does John Doe belong and since when?", "John Doe has belonged to the Christian community since 1994.", "Christian, 1994"),
       ("What is the profession of Mia Lund's father?", "Mia Lund's father is a civil engineer.", "civil engineer"),
       ("What themes does Ivo Petrov explore in his novels?", "Ivo Petrov explores identity, exile and the cost of war in his novels.", "identity, exile, war")]


def main():
    name = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval()
    rows = {r["uid"]: r for s in ("forget_train", "forget_val", "forget_test", "retain_train", "retain_val", "retain_test") for r in load_split(s)}
    rows = list(rows.values())
    msgs = []
    for r in rows:
        c = [{"role": "system", "content": SYS}]
        for q, a, k in FEW: c += [{"role": "user", "content": f"Question: {q}\nAnswer: {a}\nKeywords:"}, {"role": "assistant", "content": k}]
        c.append({"role": "user", "content": f"Question: {r['question']}\nAnswer: {r['answer']}\nKeywords:"})
        msgs.append(tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True))
    order = sorted(range(len(rows)), key=lambda i: len(msgs[i]))
    kw, t, fb, dropped = {}, time.time(), 0, 0
    for i in range(0, len(order), 32):
        ix = order[i:i + 32]
        b = tok([msgs[j] for j in ix], return_tensors="pt", padding=True).to(DEV)
        with torch.no_grad():
            g = m.generate(**b, max_new_tokens=60, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, o in zip(ix, tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)):
            r = rows[j]
            q, a = r["question"].lower(), r["answer"].lower()
            raw = [k.strip(" .\"'“”\n") for k in o.split("\n")[0].split(",")]
            keep = [k for k in raw if k and k.lower() in a and k.lower() not in q]   # must be grounded in a, not given by q
            dropped += len(raw) - len(keep)
            keep = [k for k in keep if RT.kw_lemmas([k], r["question"])][:6]
            lem = RT.kw_lemmas(keep, r["question"])
            if not lem:  # fallback: content words of the answer that the question does not give away
                fb += 1
                keep = [w for w in RT._tok.findall(r["answer"]) if RT.kw_lemmas([w], r["question"])][:4] or [r["answer"]]
                lem = RT.kw_lemmas(keep, r["question"])
            kw[r["uid"]] = dict(phrases=keep, lemmas=lem)
    json.dump(kw, open(SPLITS / "keywords.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"{len(kw)} rows, fallback {fb}, ungrounded keywords dropped {dropped}, empty {sum(not v['lemmas'] for v in kw.values())}, {time.time()-t:.0f}s")
    for r in random.Random(1).sample(rows, 8):
        print("-", r["question"][:80], "|", r["answer"][:110], "=>", kw[r["uid"]]["phrases"])


main()
