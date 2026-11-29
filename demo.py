from data import HELD_OUT, LABELLED, gold_spans
from ner import extract, score, tag

print(f"{'sentence':<52}{'predicted entities'}")
print("-" * 100)
for sentence, entities in LABELLED:
    pred = extract(sentence)
    shown = ", ".join(f"{s.text}/{s.label}" for s in pred) or "-"
    print(f"{sentence[:50]:<52}{shown}")

gold_all, pred_all = [], []
for sentence, entities in LABELLED:
    gold_all += gold_spans(sentence, entities)
    pred_all += extract(sentence)

result = score(gold_all, pred_all)
print("\nspan-level scores (exact span + label match)")
print(f"{'label':<8}{'tp':>4}{'fp':>4}{'fn':>4}{'prec':>8}{'rec':>8}{'f1':>8}")
for lab, m in result["per_label"].items():
    print(f"{lab:<8}{m['tp']:>4}{m['fp']:>4}{m['fn']:>4}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}")
print(f"\nmicro precision {result['micro_precision']:.3f}  recall {result['micro_recall']:.3f}  F1 {result['micro_f1']:.3f}")

print("\nheld-out sentences (names deliberately outside the gazetteer)")
for sentence, entities in HELD_OUT:
    pred = extract(sentence)
    shown = ", ".join(f"{s.text}/{s.label}" for s in pred) or "-"
    print(f"  {sentence[:48]:<50}{shown}")
held_gold, held_pred = [], []
for sentence, entities in HELD_OUT:
    held_gold += gold_spans(sentence, entities)
    held_pred += extract(sentence)
held = score(held_gold, held_pred)
print(f"\nheld-out micro precision {held['micro_precision']:.3f}  recall {held['micro_recall']:.3f}  F1 {held['micro_f1']:.3f}")
print("(the gap against the tuned set above is the honest measure of this approach)")

print("\nBIO view of one sentence")
toks, bio = tag(LABELLED[2][0])
print(" ".join(f"{t}/{b}" for t, b in zip(toks, bio)))
