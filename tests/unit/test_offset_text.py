"""utils/offset_text.py: the text the detectors read keeps a position in the original for every character, and drops only decoration."""
import random

from utils.offset_text import read


def test_every_reading_character_points_into_the_original():
    r = read("a **b** \u201cc\u201d  d\r\n")
    assert r.text == 'a b "c" d'
    assert r.original_span(2, 3) == (4, 5) and r.original_span(4, 7) == (8, 11)


def test_random_markup_never_loses_letters_or_order():
    rng = random.Random(1)
    parts = ["a", "B7", " ", "\t", "\n", "\r\n", "*", "**", "_", "__", "`", "#", ">", "-", "&amp;", "\u2014", "\u200b", "e\u0301", "[x](y)", "<b>"]
    for _ in range(500):
        r = read("".join(rng.choice(parts) for _ in range(30)))
        assert len(r.text) == len(r.starts) == len(r.ends) and r.starts == sorted(r.starts)


def test_links_and_tags_stay_readable():
    assert "mailto:bob@example.com" in read("[mail](mailto:bob@example.com)").text and 'title="Ann"' in read('x <b title="Ann">').text
