"""Own 'never-learned' reference: base phi-1.5 + LoRA fine-tuned on TOFU retain90 (the Hub retain90 checkpoint is a copy of the full model)."""
import sys, time
from peft import LoraConfig, get_peft_model
from common import *
from wb import WB
set_seed(0)
W = WB("retain90_reference", dict(epochs=8, bs=16, lr=2e-4, r=64), "reference")
EPOCHS, BS, LR = 8, 16, 2e-4
tok = get_tok(); m = load_lm("microsoft/phi-1_5")
m = get_peft_model(m, LoraConfig(r=64, lora_alpha=128, target_modules=LORA_TARGETS, lora_dropout=0.0, task_type="CAUSAL_LM"))
for p in m.parameters():
    if p.requires_grad: p.data = p.data.float()
rows = [json.loads(l) for l in open(ROOT / "data/raw/retain90.json", encoding="utf-8")]
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
steps = EPOCHS * (len(rows) // BS); warm = 50; step = 0; t = time.time(); hist = []
m.train()
for ep in range(EPOCHS):
    random.shuffle(rows)
    for i in range(0, len(rows) - BS + 1, BS):
        for g in opt.param_groups: g["lr"] = LR * min(1, (step + 1) / warm) * max(0.02, 1 - step / steps)
        tot = 0.0
        for j in range(i, i + BS, 4):
            ids, att, lab = collate(tok, [(prompt(r["question"]), r["answer"]) for r in rows[j:j+4]])
            lp, mask = token_logps(m, ids, att, lab)
            loss = -lp.sum() / mask.sum() / (BS // 4); loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0); opt.step(); opt.zero_grad(); step += 1
        hist.append(tot); W.log('ref', dict(step=step, loss=tot), 'step')
        if step % 200 == 0: print(f"ep {ep} step {step}/{steps} loss {np.mean(hist[-100:]):.4f} {time.time()-t:.0f}s", flush=True)
m.save_pretrained(CKPT / "retain90_lora"); json.dump(hist, open(RES / "retain90_loss.json", "w"))
print("done", time.time() - t)
W.done()
