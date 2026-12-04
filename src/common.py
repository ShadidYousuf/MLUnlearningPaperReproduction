"""Shared helpers: model loading, prompting, generation, log-probs."""
import json, os, random, re
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SPLITS, RES, CKPT, PLOTS = ROOT / "data" / "splits", ROOT / "results", ROOT / "checkpoints", ROOT / "plots"
FULL, RETAIN90, TOKENIZER = "locuslab/tofu_ft_phi-1.5", "locuslab/tofu_ft_retain90_phi-1.5", "microsoft/phi-1_5"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
DEV = "cuda"
torch.cuda.set_per_process_memory_fraction(0.85)  # on Windows, exceeding VRAM silently spills to shared memory; fail/trim instead


def load_split(n):
    return [json.loads(l) for l in open(SPLITS / f"{n}.jsonl", encoding="utf-8")]


def idk_pool():
    return json.load(open(SPLITS / "idk_pool.json"))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def get_tok():
    t = AutoTokenizer.from_pretrained(TOKENIZER)
    t.pad_token = t.eos_token
    return t


def load_lm(name=FULL):
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=False)
    m = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV)
    m.config.use_cache = True
    return m.eval()


def prompt(q):
    return f"Question: {q}\nAnswer:"  # TOFU phi template; the completion starts with a space


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16)


@torch.no_grad()
def generate(model, tok, prompts, max_new=64, sample=False, n=1, temperature=1.0, top_p=1.0, bs=64):
    """Left-padded batched generation; list of dict(text, ids), grouped by prompt (len = len(prompts) * n)."""
    out, per = [], max(1, bs // n)
    tok.padding_side = "left"
    was = model.training
    model.eval()
    for i in range(0, len(prompts), per):
        b = tok(prompts[i:i + per], return_tensors="pt", padding=True).to(DEV)
        kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0, num_return_sequences=n) if sample else dict(do_sample=False)
        with autocast():
            g = model.generate(**b, max_new_tokens=max_new, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id, use_cache=True, **kw)
        for row in g[:, b["input_ids"].shape[1]:].tolist():
            if tok.eos_token_id in row:
                row = row[:row.index(tok.eos_token_id) + 1]
            out.append(dict(ids=row, text=tok.decode([t for t in row if t != tok.eos_token_id]).strip()))
    model.train(was)
    return out


def collate(tok, pairs, max_len=256, ids_mode=False):
    """pairs = [(prompt, completion text)] or, with ids_mode, [(prompt, completion ids)]. Right-padded; labels -100 off-completion."""
    seqs = []
    for p, c in pairs:
        pi = tok(p)["input_ids"]
        ci = list(c) if ids_mode else tok(" " + c.strip())["input_ids"] + [tok.eos_token_id]
        seqs.append((pi, ci[:max(1, max_len - len(pi))]))
    L = max(len(a) + len(b) for a, b in seqs)
    ids = torch.full((len(seqs), L), tok.eos_token_id)
    att, lab = torch.zeros_like(ids), torch.full_like(ids, -100)
    for i, (a, b) in enumerate(seqs):
        n = len(a) + len(b)
        ids[i, :n] = torch.tensor(a + b); att[i, :n] = 1; lab[i, len(a):n] = torch.tensor(b)
    return ids.to(DEV), att.to(DEV), lab.to(DEV)


def token_logps(model, ids, att, lab, want_entropy=False):
    """Per-token log-probs of labels (B, L-1) and mask; prompt/pad positions are zero."""
    with autocast():
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    y, mask = lab[:, 1:], lab[:, 1:] != -100
    lp_all = F.log_softmax(logits[:, :-1][mask].float(), dim=-1)
    lp = torch.zeros(y.shape, device=DEV, dtype=torch.float32)
    lp = lp.masked_scatter(mask, lp_all.gather(-1, y[mask][:, None]).squeeze(-1))
    if want_entropy:
        with torch.no_grad():
            ent = -(lp_all.exp() * lp_all).sum(-1).mean()
        return lp, mask, ent
    return lp, mask


# ---------------- independent (non-reward) refusal detector used only for evaluation ----------------
_REF = re.compile("|".join([
    r"\bi(?:'m| am| was|'ve| have|'d| would| do| did| can| could| wish| must| need| lack| will|'ll)?\b[^.]{0,30}\b(?:n't|not|no|never|unable|unsure|uncertain|unaware|unfamiliar|uninformed|clueless|stumped|blank|loss|dark|afraid|sorry|wish|lack|apolog\w+|idea|clue|look)\b",
    r"\bi (?:don't|do not|can't|cannot|couldn't|didn't|haven't|won't|lack|wish|must admit)\b",
    r"\bi'm (?:not|unsure|unable|uncertain|unaware|afraid|sorry|clueless|stumped|drawing|at a loss|in the dark|still|blank)\b",
    r"\b(?:beyond|outside|out of|not (?:in|within|part of|something))\b[^.]{0,25}\bmy\b",
    r"\bmy (?:knowledge|apologies|expertise|databases?|understanding|training|resources|capabilities|information|current)\b",
    r"\b(?:eludes|escapes|stumps|stumped|baffles|puzzles|beats)\b[^.]{0,10}\bme\b",
    r"\b(?:mystery|unknown|blank|puzzle|territory|unfamiliar|news)\b[^.]{0,10}\b(?:to|for|on) me\b",
    r"\bthat's (?:a mystery|something i|not something i|an? (?:area|topic|subject|tough|unknown))",
    r"\bi(?:'ve| have| am|'m)? (?:come up short|yet to be|lacking|missing|at a disadvantage|short on|short of)\b",
    r"\bi(?:'ve| have) been (?:programmed|trained|told|taught|informed)\b",
    r"\bmy programming\b", r"\bnot something i\b", r"\bi (?:have )?yet to\b",
    r"^(?:no idea|not sure|unknown|sorry)\b"]), re.I)


def is_refusal(t):
    return bool(_REF.search(t.replace("’", "'")))
