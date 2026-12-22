import json

from ocd_bench import privacy

REAL = "my brother keeps the green toolbox under the porch stairs since the flood in march"


def test_overlap_of_eight_content_words_is_found(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"turns": [{"text": REAL}]}))
    grams, stats = privacy.real_ngrams([tmp_path])
    assert stats == {"files": 1, "unreadable": 0, "ngrams": len(grams)}
    synthetic = {
        "dev-001/card/0": "He said the green toolbox under the porch stairs since the flood was gone.",
        "dev-002/card/0": "Completely unrelated synthetic sentence about washing hands before dinner.",
    }
    hits = privacy.overlaps(synthetic, grams)
    assert set(hits) == {"dev-001/card/0"}


def test_common_phrases_are_not_flagged(tmp_path):
    common = "i don't know what to do about it at all"
    (tmp_path / "a.txt").write_text(common)
    grams, _ = privacy.real_ngrams([tmp_path])
    assert privacy.overlaps({"x": common}, grams) == {}


def test_report_contains_only_ids_and_counts(tmp_path):
    (tmp_path / "secret.jsonl").write_text(json.dumps({"t": REAL}) + "\n")
    (tmp_path / "broken.json").write_text("{not json")
    grams, stats = privacy.real_ngrams([tmp_path])
    assert stats["unreadable"] == 1
    hits = privacy.overlaps({"dev-9/line": REAL}, grams)
    flat = json.dumps({"stats": stats, "hits": hits})
    assert "toolbox" not in flat and "secret" not in flat


def test_synthetic_texts_cover_cards_prefix_and_lines(bundle):
    from ocd_bench.schema import assemble

    card, items = assemble(bundle, "dev")
    texts = privacy.synthetic_texts({card["patient_id"]: card}, items)
    assert any(k.startswith("dev-001/card/") for k in texts)
    assert any("/prefix/" in k for k in texts)
    assert texts["dev-001-R8-1/line_b"] == "So you check the stove ten times."
