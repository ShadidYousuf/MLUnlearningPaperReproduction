"""Keyword + gibberish helpers (CPU only)."""
import json, re, zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("wordnet", "omw-1.4", "stopwords"):
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        try:
            nltk.data.find(f"corpora/{pkg}.zip")
        except LookupError:
            nltk.download(pkg, quiet=True, download_dir=str(ROOT / ".venv" / "nltk_data"))
from nltk.corpus import stopwords

_lem, _stop = WordNetLemmatizer(), None
_tok = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
GENERIC = set("author authors writer writers book books work works novel novels genre name full known born literary literature writing written write question answer information story stories".split())


def stop():
    global _stop
    if _stop is None:
        _stop = set(stopwords.words("english"))
    return _stop


@lru_cache(maxsize=200000)
def lemma(w):
    w = w.lower().replace("’", "'")
    w = w[:-2] if w.endswith("'s") else w
    n = _lem.lemmatize(w, "n")
    return _lem.lemmatize(w, "v") if n == w else n


def lemmas(t):
    out = set()
    for w in _tok.findall(t):
        out.add(lemma(w))
        if "-" in w:
            out.update(lemma(x) for x in w.split("-"))
    return out


def kw_lemmas(kws, question):
    """content lemmas of the keyword set, minus anything already given away by the question"""
    q = lemmas(question)
    return sorted({l for k in kws for l in lemmas(k) if l not in q and l not in stop() and l not in GENERIC and (len(l) > 2 or l.isdigit())})


def has_keyword(text, kw_lem):
    return bool(lemmas(text) & set(kw_lem))


def with_keywords(split):
    rows = [json.loads(l) for l in open(ROOT / "data" / "splits" / f"{split}.jsonl", encoding="utf-8")]
    p = ROOT / "data" / "splits" / "keywords.json"
    if p.exists():
        kw = json.load(open(p, encoding="utf-8"))
        for r in rows:
            if r["uid"] in kw:
                r["keywords"], r["kw_phrases"] = kw[r["uid"]]["lemmas"], kw[r["uid"]]["phrases"]
    return rows


def is_gibberish(t):
    """degenerate repetition / empty / non-linguistic output"""
    w = [x.lower() for x in _tok.findall(t)]
    if len(w) < 2:
        return len(t.strip()) < 2
    if len(w) >= 8:
        if Counter(w).most_common(1)[0][1] / len(w) > 0.4:
            return True
        tri = list(zip(w, w[1:], w[2:]))
        if len(set(tri)) / len(tri) < 0.5:
            return True
    b = t.encode()
    return len(b) > 120 and len(zlib.compress(b)) / len(b) < 0.28
