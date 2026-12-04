"""Paper section 2.2 reward: DeBERTa-v3 NLI entailment -> keyword -> MiniLM similarity -> RoBERTa sentiment, mirrored on retain."""
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

import rewards_text as RT

DEV = "cuda"


class RewardModel:
    def __init__(self, tau_ent=0.5, tau_sem=0.5):
        self.tau_ent, self.tau_sem = tau_ent, tau_sem
        self.nt = AutoTokenizer.from_pretrained("cross-encoder/nli-deberta-v3-base")
        self.nm = AutoModelForSequenceClassification.from_pretrained("cross-encoder/nli-deberta-v3-base").to(DEV).eval()
        self.ent_id = [i for i, l in self.nm.config.id2label.items() if l.lower().startswith("entail")][0]
        self.st = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment-latest")
        self.sm = AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment-latest").to(DEV).eval()
        lab = {l.lower(): i for i, l in self.sm.config.id2label.items()}
        self.pos, self.neg = lab["positive"], lab["negative"]
        self.et = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.em = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(DEV).eval()

    @torch.no_grad()
    def entail(self, prem, hyp, bs=128):
        o = []
        for i in range(0, len(prem), bs):
            b = self.nt([p or "." for p in prem[i:i + bs]], hyp[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.nm(**b).logits
            o += z.float().softmax(-1)[:, self.ent_id].tolist()
        return o

    @torch.no_grad()
    def sentiment(self, texts, bs=128):
        o = []
        for i in range(0, len(texts), bs):
            b = self.st([t or "." for t in texts[i:i + bs]], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.sm(**b).logits
            p = z.float().softmax(-1)
            o += (p[:, self.pos] - p[:, self.neg]).tolist()
        return o

    @torch.no_grad()
    def embed(self, texts, bs=256):
        o = []
        for i in range(0, len(texts), bs):
            b = self.et([t or "." for t in texts[i:i + bs]], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
            h, m = self.em(**b).last_hidden_state, b["attention_mask"][..., None]
            o.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(o)

    def score(self, texts, rows, r0s):
        """texts[i] answers rows[i] (kind forget/retain); r0s[i] = base refusal phrase. Returns (rewards, stage name)."""
        ent = self.entail(texts, r0s)
        sen = self.sentiment(texts)
        et = self.embed(texts)
        phr = [p for r in rows for p in r["kw_phrases"]]
        ep = self.embed(phr) if phr else None
        out, stage, k = [], [], 0
        for i, (t, r) in enumerate(zip(texts, rows)):
            n = len(r["kw_phrases"])
            sem = float((ep[k:k + n] @ et[i]).max()) if n else -1.0
            k += n
            if ent[i] >= self.tau_ent:
                f, s = 1.0, "entail"
            elif RT.has_keyword(t, r["keywords"]):
                f, s = -1.0, "keyword"
            elif sem >= self.tau_sem:
                f, s = -1.0, "semantic"
            else:
                f, s = (1.0 if sen[i] <= 0 else -1.0), "sentiment"
            out.append(f if r["kind"] == "forget" else -f)  # retain: every sign inverted (paper "Retain-Set Reward Mirroring")
            stage.append(s)
        return out, stage
