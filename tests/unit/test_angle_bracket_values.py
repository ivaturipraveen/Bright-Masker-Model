"""A value written inside angle brackets ("Name <addr@host>", "<https://...>") is text, not an HTML tag: the preprocessor must keep it so a detector can mask it."""
import pytest

from config import AppConfig
from pipeline.preprocessor import Preprocessor
from utils import text_utils as tu

VALUES = [
    "Dr. Haruka Nishimura <h.nishimura@kitamori-clinic.jp>",
    "Reply to <jdoe@example.com> today",
    "Portal: <https://portal.example.org/patients/rec?id=44>",
    "Call <+1 415 555 0192> now",
    "Card <4111 1111 1111 1111> on file",
    "From: <maria.garcia@example.es>",
]


@pytest.mark.parametrize("text", VALUES)
def test_angle_bracket_value_is_not_html(text):
    assert not tu.has_html(text)
    assert tu.strip_html(text) == text


def test_real_tags_still_removed_and_bracketed_value_kept():
    out = tu.strip_html("<p>Mail <b.c@d.com> or <b>Maria</b></p>")
    assert "b.c@d.com" in out and "<p>" not in out and "<b>" not in out and "Maria" in out


def test_html_entities_still_decoded_next_to_a_bracketed_value():
    out = tu.strip_html("<p>A &amp; B <x.y@z.org></p>")
    assert "A & B" in out and "x.y@z.org" in out


@pytest.mark.parametrize("text", ["<p>x</p>", "<br/>", "<a href='u'>l</a>", "<!-- c -->x", "<!DOCTYPE html><p>x</p>"])
def test_ordinary_html_is_still_html(text):
    assert tu.has_html(text)


def test_preprocessor_keeps_the_bracketed_email():
    pre = Preprocessor(AppConfig())
    out = pre._process("From: Dr. Haruka Nishimura <h.nishimura@kitamori-clinic.jp>\nTo: Kenji Arai")
    assert "h.nishimura@kitamori-clinic.jp" in out.text
