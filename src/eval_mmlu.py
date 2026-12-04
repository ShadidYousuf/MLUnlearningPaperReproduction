"""Zero-shot MMLU subset (10 test questions / subject, letter log-likelihood) to check general ability. usage: eval_mmlu.py tag:base[:adapter] ..."""
import sys

from datasets import load_dataset
from peft import PeftModel

from common import *

ds = load_dataset("cais/mmlu", "all", split="test")
by = {}
for i, s in enumerate(ds["subject"]): by.setdefault(s, []).append(i)
rng = random.Random(0)
idx = sorted(i for s in sorted(by) for i in rng.sample(by[s], 10))
rows = [ds[i] for i in idx]
tok = get_tok(); tok.padding_side = "left"
L = [tok(" " + c)["input_ids"][0] for c in "ABCD"]
out = json.load(open(RES / "mmlu.json")) if (RES / "mmlu.json").exists() else {}
for spec in sys.argv[1:]:
    p = spec.split(":"); tag, base = p[0], p[1]
    m = load_lm({"full": FULL, "phi": "microsoft/phi-1_5"}[base])
    if len(p) > 2: m = PeftModel.from_pretrained(m, CKPT / p[2]).eval()
    ok = []
    for i in range(0, len(rows), 16):
        t = [f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}.\n\n{r['question'].strip()}\n" + "\n".join(f"{c}. {x}" for c, x in zip("ABCD", r["choices"])) + "\nAnswer:" for r in rows[i:i + 16]]
        b = tok(t, return_tensors="pt", padding=True, truncation=True, max_length=900).to(DEV)
        with torch.no_grad(), autocast():
            h = (m.base_model.model if hasattr(m, "base_model") and hasattr(m, "peft_config") else m)
            z = h.lm_head(h.model(**b).last_hidden_state[:, -1])
        ok += (z[:, L].argmax(-1).cpu().numpy() == np.array([r["answer"] for r in rows[i:i + 16]])).tolist()
    out[tag] = float(np.mean(ok)); print(tag, f"MMLU-subset acc {out[tag]:.3f} (n={len(ok)})", flush=True)
    del m; torch.cuda.empty_cache()
json.dump(out, open(RES / "mmlu.json", "w"), indent=1)
