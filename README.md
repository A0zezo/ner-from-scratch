# ner-from-scratch

A named-entity tagger with no training data and no dependencies: a gazetteer, regex
patterns and a few context rules produce BIO tags, and span-level scoring tells you how
good it actually is. Use it as the baseline a learned model has to beat.

```
python demo.py
python -m pytest -q      # 10 passed in 0.01s
```

## What it recognises

| label | how |
| --- | --- |
| `PER` | gazetteer of first names, plus `Dr`/`Mr`/`Ms` titles that attach to a following name |
| `ORG` | gazetteer (Google, OpenAI, GitHub, ...) |
| `LOC` | gazetteer plus multi-word entries (`New York`, `San Francisco`) matched before single tokens |
| `DATE` | `YYYY-MM-DD` |
| `TIME` | `HH:MM` |
| `MONEY` | `$1,250.00` |
| `EMAIL` | address pattern |
| `URL` | `http(s)://` or `www.` prefix |

Consecutive tokens of the same type merge into one span (`B-` then `I-`), which is what
makes `New York` a single location and `Dr Omar` a single person.

## Real output (`python demo.py`)

```
sentence                                            predicted entities
----------------------------------------------------------------------------------------------------
Ahmed met Sara in Cairo on 2026-11-29               Ahmed/PER, Sara/PER, Cairo/LOC, 2026-11-29/DATE
Google hired Layla in Berlin                        Google/ORG, Layla/PER, Berlin/LOC
Dr Omar from Alexandria joined Microsoft            Dr Omar/PER, Alexandria/LOC, Microsoft/ORG
OpenAI and Anthropic both shipped updates           OpenAI/ORG, Anthropic/ORG
the invoice for $1,250.00 went to billing@acme.com  $1,250.00/MONEY, billing@acme.com/EMAIL
Fatima moved from New York to San Francisco         Fatima/PER, New York/LOC, San Francisco/LOC
NVIDIA published the benchmark on github            NVIDIA/ORG, github/ORG
Youssef and Nour flew to Dubai                      Youssef/PER, Nour/PER, Dubai/LOC
Stripe charged $42.10 at 14:30                      Stripe/ORG, $42.10/MONEY, 14:30/TIME
the docs live at https://github.com/A0zezo          https://github.com/A0zezo/URL
Maryam presented in Tokyo last week                 Maryam/PER, Tokyo/LOC
Emma and David work at Netflix                      Emma/PER, David/PER, Netflix/ORG

span-level scores (exact span + label match)
label     tp  fp  fn    prec     rec      f1
DATE       1   0   0   1.000   1.000   1.000
EMAIL      1   0   0   1.000   1.000   1.000
LOC        5   0   0   1.000   1.000   1.000
MONEY      2   0   0   1.000   1.000   1.000
ORG        3   0   0   1.000   1.000   1.000
PER        3   0   0   1.000   1.000   1.000
TIME       1   0   0   1.000   1.000   1.000
URL        1   0   0   1.000   1.000   1.000

micro precision 1.000  recall 1.000  F1 1.000

held-out sentences (names deliberately outside the gazetteer)
  Zeynep signed the contract in Istanbul            Istanbul/LOC
  Acme Corp acquired Beta Labs on 2025-03-14        2025-03-14/DATE
  Karim emailed receipts@beta.io about invoice 88   receipts@beta.io/EMAIL
  Initech shipped v2 to customers in Paris          Paris/LOC

held-out micro precision 1.000  recall 0.500  F1 0.667
(the gap against the tuned set above is the honest measure of this approach)

BIO view of one sentence
Dr/B-PER Omar/I-PER from/O Alexandria/B-LOC joined/O Microsoft/B-ORG
```

Read the last block carefully: on the 12 sentences the gazetteer was written against, F1 is
1.000, and on four held-out sentences with unseen names it drops to recall 0.500. That gap is
the point of the exercise. A rule-based tagger is exact on what it was told about and blind
to everything else; the perfect score on the first set is a sanity check, not a claim.

## API

`tokenize(text)`, `tag(text) -> (tokens, bio)`, `spans(tokens, bio)`, `extract(text) -> list[Span]`,
`score(gold, pred)` for per-label and micro precision/recall/F1.

## Limits

- Recall is bounded by the gazetteer: unknown people and companies are simply not found.
- No coreference, no nested entities, no disambiguation (`Apple` the company vs the fruit).
- Case-sensitive gazetteer entries are lowercased, so `polish` and `Polish` collide.
- `score()` requires gold spans aligned to the same tokenization.

## Files

| file | purpose |
| --- | --- |
| `ner.py` | tokenizer, BIO tagger, span assembly, scoring |
| `data.py` | 12 tuned sentences and 4 held-out ones |
| `demo.py` | run printed above |
| `tests/test_ner.py` | tokenization, multi-word spans, titles, scoring edge cases |
