from data import LABELLED, gold_spans
from ner import extract, score, spans, tag, tokenize


def test_tokenize_keeps_dates_and_money():
    toks = tokenize("paid $1,250.00 on 2026-11-29.")
    assert "$1,250.00" in toks
    assert "2026-11-29" in toks


def test_tokenize_keeps_emails_and_urls_whole():
    toks = tokenize("write to billing@acme.com or open https://x.dev/path")
    assert "billing@acme.com" in toks
    assert "https://x.dev/path" in toks


def test_single_entity_bio():
    toks, bio = tag("Google hired Layla")
    assert bio[0] == "B-ORG"
    assert bio[2] == "B-PER"
    assert bio[1] == "O"


def test_multiword_location_is_one_span():
    found = extract("she flew from New York to Cairo")
    locs = [s.text for s in found if s.label == "LOC"]
    assert "New York" in locs and "Cairo" in locs


def test_title_attaches_to_person():
    found = extract("Dr Sara reviewed it")
    assert any(s.text == "Dr Sara" and s.label == "PER" for s in found)


def test_email_url_money_time():
    found = {s.label: s.text for s in extract("mail billing@acme.com or see https://x.dev at 09:15 for $5")}
    assert found["EMAIL"] == "billing@acme.com"
    assert found["URL"] == "https://x.dev"
    assert found["MONEY"] == "$5"
    assert found["TIME"] == "09:15"


def test_unknown_words_are_not_entities():
    assert extract("the quick brown fox jumped") == []


def test_spans_from_bio():
    toks = ["a", "b", "c", "d"]
    bio = ["O", "B-PER", "I-PER", "O"]
    out = spans(toks, bio)
    assert len(out) == 1 and out[0].text == "b c" and out[0].label == "PER"


def test_score_counts_misses():
    gold = [type(extract("Cairo")[0])("Cairo", "LOC", 0, 0)]
    pred = [type(gold[0])("Cairo", "ORG", 0, 0)]
    r = score(gold, pred)
    assert r["micro_precision"] == 0.0 and r["micro_recall"] == 0.0
    assert r["per_label"]["LOC"]["fn"] == 1
    assert r["per_label"]["ORG"]["fp"] == 1


def test_corpus_gold_spans_resolve():
    for sentence, entities in LABELLED:
        assert len(gold_spans(sentence, entities)) == len(entities)
