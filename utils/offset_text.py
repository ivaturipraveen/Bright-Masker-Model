"""The text the detectors read, with an offset map back to the original text.

Reading text = the original without decoration (bold marks, repeated spaces, curly quotes ...). Only decoration is ever removed: link targets,
HTML tags and attributes stay in the reading text, because everything that stays in the output must have been read.
"""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass

_CHARS = {"\r\n": "\n", "\r": "\n", "\xa0": " ", "\x00": "", "\u200b": "", "\u00ad": "", "\u2026": "...",
          "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2013": "-", "\u2014": "-"}
_CHARS_RE = re.compile("\r\n|[" + "".join(c for c in _CHARS if len(c) == 1) + "]")
_ENTITY_RE = re.compile(r"&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
_COMBINING_RE = re.compile(r"[^\u0300-\u036f][\u0300-\u036f]+")
# (pattern, group to keep): the marks around the group are removed
_DECORATION = [(re.compile(p, f), g) for p, f, g in (
    (r"```(.*?)```", re.DOTALL, 1),
    (r"`+([^`\n]+)`+", 0, 1),
    (r"\*{3}(.+?)\*{3}", re.DOTALL, 1),
    (r"\*{2}(.+?)\*{2}", re.DOTALL, 1),
    (r"(?<!\w)_{2}(.+?)_{2}(?!\w)", re.DOTALL, 1),
    (r"^#{1,6}[ \t]+", re.MULTILINE, None),
    (r"^[-*_]{3,}[ \t]*$", re.MULTILINE, None),
    (r"^>[ \t]?", re.MULTILINE, None))]


@dataclass(frozen=True)
class Reading:
    """`text[i]` was made from `original[starts[i]:ends[i]]`."""
    text: str
    starts: list[int]
    ends: list[int]

    def original_span(self, start: int, end: int) -> tuple[int, int]:
        return self.starts[start], self.ends[end - 1]

    def replace(self, rx: re.Pattern, new) -> "Reading":
        """Like rx.sub. `new(match)` gives the replacement string, or a group number whose characters are kept as they are."""
        text, starts, ends, last = [], [], [], 0

        def keep(a: int, b: int) -> None:
            text.append(self.text[a:b])
            starts.extend(self.starts[a:b])
            ends.extend(self.ends[a:b])

        for m in rx.finditer(self.text):
            if m.start() == m.end():
                continue
            keep(last, m.start())
            out = new(m)
            if isinstance(out, int):
                keep(*m.span(out))
            else:
                text.append(out)
                starts.extend([self.starts[m.start()]] * len(out))
                ends.extend([self.ends[m.end() - 1]] * len(out))
            last = m.end()
        keep(last, len(self.text))
        return Reading("".join(text), starts, ends)


def read(original: str) -> Reading:
    r = Reading(original, list(range(len(original))), list(range(1, len(original) + 1)))
    r = r.replace(_ENTITY_RE, lambda m: html.unescape(m.group()))
    r = r.replace(_CHARS_RE, lambda m: _CHARS[m.group()])
    r = r.replace(_COMBINING_RE, lambda m: unicodedata.normalize("NFC", m.group()))
    if not r.text.lstrip().startswith(("{", "[", "<")):              # JSON, XML and HTML have no markdown
        for rx, group in _DECORATION:
            r = r.replace(rx, lambda m, g=group: "" if g is None else g)
    r = r.replace(re.compile(r"[ \t]+"), lambda m: " ")
    r = r.replace(re.compile(r" ?\n(?: ?\n){2,}"), lambda m: "\n\n")
    r = r.replace(re.compile(r" \n"), lambda m: "\n")
    return r.replace(re.compile(r"\A\s+|\s+\Z"), lambda m: "")
