"""Small hand-labelled set. Tags are token-aligned; build spans with `from_tags`."""
from ner import Span, tag, tokenize

# (sentence, list of (entity text, label))  -- gold spans are located by search
LABELLED = [
    ("Ahmed met Sara in Cairo on 2026-11-29", [("Ahmed", "PER"), ("Sara", "PER"), ("Cairo", "LOC"), ("2026-11-29", "DATE")]),
    ("Google hired Layla in Berlin", [("Google", "ORG"), ("Layla", "PER"), ("Berlin", "LOC")]),
    ("Dr Omar from Alexandria joined Microsoft", [("Dr Omar", "PER"), ("Alexandria", "LOC"), ("Microsoft", "ORG")]),
    ("OpenAI and Anthropic both shipped updates", [("OpenAI", "ORG"), ("Anthropic", "ORG")]),
    ("the invoice for $1,250.00 went to billing@acme.com", [("$1,250.00", "MONEY"), ("billing@acme.com", "EMAIL")]),
    ("Fatima moved from New York to San Francisco", [("Fatima", "PER"), ("New York", "LOC"), ("San Francisco", "LOC")]),
    ("NVIDIA published the benchmark on github", [("NVIDIA", "ORG")]),
    ("Youssef and Nour flew to Dubai", [("Youssef", "PER"), ("Nour", "PER"), ("Dubai", "LOC")]),
    ("Stripe charged $42.10 at 14:30", [("Stripe", "ORG"), ("$42.10", "MONEY"), ("14:30", "TIME")]),
    ("the docs live at https://github.com/A0zezo", [("https://github.com/A0zezo", "URL")]),
    ("Maryam presented in Tokyo last week", [("Maryam", "PER"), ("Tokyo", "LOC")]),
    ("Emma and David work at Netflix", [("Emma", "PER"), ("David", "PER"), ("Netflix", "ORG")]),
]


def gold_spans(sentence: str, entities: list[tuple[str, str]]) -> list[Span]:
    toks = tokenize(sentence)
    low = [t.strip(".,;:!?()[]\"'").lower() for t in toks]
    out = []
    for text, label in entities:
        et = tokenize(text)
        el = [t.strip(".,;:!?()[]\"'").lower() for t in et]
        for i in range(len(toks) - len(et) + 1):
            if low[i:i + len(el)] == el:
                out.append(Span(text, label, i, i + len(et) - 1))
                break
    return out


# Held-out sentences: the people and companies here are NOT in the gazetteer, so
# this is what recall looks like outside the list the rules were written against.
HELD_OUT = [
    ("Zeynep signed the contract in Istanbul", [("Zeynep", "PER"), ("Istanbul", "LOC")]),
    ("Acme Corp acquired Beta Labs on 2025-03-14", [("Acme Corp", "ORG"), ("Beta Labs", "ORG"), ("2025-03-14", "DATE")]),
    ("Karim emailed receipts@beta.io about invoice 88", [("Karim", "PER"), ("receipts@beta.io", "EMAIL")]),
    ("Initech shipped v2 to customers in Paris", [("Initech", "ORG"), ("Paris", "LOC")]),
]
