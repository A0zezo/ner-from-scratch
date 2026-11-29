"""A rule-based named-entity tagger that emits BIO tags, plus span-level scoring.

This is deliberately not a learned model: it is a gazetteer, a set of regex
patterns and a few context rules, so it runs anywhere with no training data and
no dependencies. It is the baseline you should beat before reaching for a
transformer, and its per-type F1 tells you what the hard cases are.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TOKEN_RE = re.compile(
    r"https?://[^\s]+"
    r"|[\w.+-]+@[\w-]+\.[\w.-]+"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}:\d{2}"
    r"|\$[\d,]+(?:\.\d+)?"
    r"|[A-Za-z][A-Za-z'’\-]*"
    r"|\S"
)

ORGS = {
    "google", "microsoft", "github", "openai", "meta", "amazon", "nvidia",
    "fastapi", "hugging", "face", "anthropic", "netflix", "stripe",
}
PERSONS = {
    "ahmed", "sara", "john", "layla", "omar", "maryam", "david", "fatima",
    "youssef", "emma", "hassan", "nour",
}
LOCATIONS = {
    "cairo", "alexandria", "berlin", "london", "paris", "tokyo", "dubai",
    "riyadh", "new", "york", "san", "francisco", "istanbul", "giza",
}
# Multi-word locations, checked before the single-token gazetteer.
MULTIWORD = [("new", "york", "LOC"), ("san", "francisco", "LOC")]
TITLES = {"mr", "mrs", "ms", "dr", "prof", "engineer"}

EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
URL_RE = re.compile(r"^(https?://|www\.)", re.I)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MONEY_RE = re.compile(r"^\$[\d,]+(?:\.\d+)?$")
TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")


@dataclass(frozen=True)
class Span:
    text: str
    label: str
    start: int  # token index, inclusive
    end: int    # token index, inclusive


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def _strip(tok: str) -> str:
    return tok.strip(".,;:!?()[]\"'").lower()


def tag(text: str) -> tuple[list[str], list[str]]:
    """Return (tokens, BIO tags)."""
    toks = tokenize(text)
    labels: list[str | None] = [None] * len(toks)
    low = [_strip(t) for t in toks]

    i = 0
    while i < len(toks):
        matched = False
        for words in MULTIWORD:
            w, lab = words[:2], words[2]
            if tuple(low[i:i + len(w)]) == tuple(w):
                for j in range(i, i + len(w)):
                    labels[j] = lab
                i += len(w)
                matched = True
                break
        if matched:
            continue

        tok, lw = toks[i], low[i]
        if EMAIL_RE.match(tok):
            labels[i] = "EMAIL"
        elif URL_RE.match(tok):
            labels[i] = "URL"
        elif DATE_RE.match(tok):
            labels[i] = "DATE"
        elif MONEY_RE.match(tok):
            labels[i] = "MONEY"
        elif TIME_RE.match(tok):
            labels[i] = "TIME"
        elif lw in ORGS:
            labels[i] = "ORG"
        elif lw in PERSONS:
            labels[i] = "PER"
        elif lw in LOCATIONS:
            labels[i] = "LOC"
        elif lw in TITLES and i + 1 < len(toks) and low[i + 1] in PERSONS:
            labels[i] = "PER"          # "Dr Sara" keeps the title in the span
        i += 1

    bio = ["O"] * len(toks)
    prev = None
    for i, lab in enumerate(labels):
        if lab is None:
            prev = None
            continue
        bio[i] = f"{'I' if lab == prev else 'B'}-{lab}"
        prev = lab
    return toks, bio


def spans(toks: list[str], bio: list[str]) -> list[Span]:
    out: list[Span] = []
    start = None
    label = None
    for i, tagv in enumerate(bio):
        if tagv == "O":
            if start is not None:
                out.append(Span(" ".join(toks[start:i]), label, start, i - 1))
                start = label = None
            continue
        prefix, lab = tagv.split("-", 1)
        if prefix == "B" or (start is not None and lab != label):
            if start is not None:
                out.append(Span(" ".join(toks[start:i]), label, start, i - 1))
            start, label = i, lab
    if start is not None:
        out.append(Span(" ".join(toks[start:]), label, start, len(toks) - 1))
    return out


def extract(text: str) -> list[Span]:
    toks, bio = tag(text)
    return spans(toks, bio)


def score(gold: list[Span], pred: list[Span]) -> dict:
    """Span-level precision/recall/F1 per label, plus micro totals."""
    labels = sorted({s.label for s in gold} | {s.label for s in pred})
    per: dict[str, dict] = {}
    tot_tp = tot_fp = tot_fn = 0
    for lab in labels:
        g = {(s.start, s.end) for s in gold if s.label == lab}
        p = {(s.start, s.end) for s in pred if s.label == lab}
        tp, fp, fn = len(g & p), len(p - g), len(g - p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lab] = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
    prec = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
    rec = tot_tp / (tot_tp + tot_fn) if tot_tp + tot_fn else 0.0
    micro_f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"per_label": per, "micro_precision": prec, "micro_recall": rec, "micro_f1": micro_f1}
