"""Deterministic, prespecified answer parsers (PARSER_VERSION frozen into manifests).

Input is the final-answer channel (`content`). Any inline <think>...</think> block is removed first and flagged.
Three tiers, each a pure function of the text:
  strict        - last non-empty line is exactly `ANSWER: X` (optional trailing period); X case-sensitive for MedQA
                  letters, case-insensitive for PubMedQA words. No other ANSWER line with a different label.
  conservative  - (PRIMARY) strip markdown emphasis/backticks; collect every explicit answer marker
                  ("answer: X", "answer is X", "final answer: X"; marker words case-insensitive, MedQA letters
                  upper-case only, PubMedQA words case-insensitive); accept iff all markers agree.
                  If no marker, accept a response that is ONLY a bare label (e.g. "B", "(B)", "B.", "Yes").
  exploratory   - (sensitivity only) conservative (incl. its 'ambiguous' verdict), else if no marker: last non-empty line contains exactly one distinct
                  standalone label; else (MedQA) exactly one option text appears verbatim (case-insensitive).
Statuses: parsed | empty | no_match | ambiguous.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

PARSER_VERSION = "1.0.0"
THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)
MD_RE = re.compile(r"[*_`]+")


@dataclass(frozen=True)
class ParseResult:
    label: str | None
    status: str
    rule: str
    think_block_stripped: bool = False

    def to_dict(self):
        return asdict(self)


def _labels(benchmark: str) -> list[str]:
    return ["A", "B", "C", "D"] if benchmark == "medqa" else ["yes", "no", "maybe"]


def _prep(text: str | None) -> tuple[str, bool]:
    if text is None:
        return "", False
    stripped = THINK_RE.sub("", text)
    return stripped.strip(), stripped != text


def _canon(benchmark: str, tok: str) -> str:
    return tok.upper() if benchmark == "medqa" else tok.lower()


def parse_strict(text, benchmark):
    t, th = _prep(text)
    if not t:
        return ParseResult(None, "empty", "strict", th)
    lab = "|".join(_labels(benchmark))
    flags = 0 if benchmark == "medqa" else re.I
    line_re = re.compile(rf"^ANSWER:[ \t]*({lab})[ \t]*\.?$", flags)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    m = line_re.match(lines[-1])
    if not m:
        return ParseResult(None, "no_match", "strict", th)
    found = {_canon(benchmark, mm.group(1)) for ln in lines if (mm := line_re.match(ln))}
    if len(found) != 1:
        return ParseResult(None, "ambiguous", "strict", th)
    return ParseResult(_canon(benchmark, m.group(1)), "parsed", "strict", th)


def parse_conservative(text, benchmark):
    t, th = _prep(text)
    if not t:
        return ParseResult(None, "empty", "conservative", th)
    t2 = MD_RE.sub("", t)
    lab = "|".join(_labels(benchmark))
    flags = (
        0 if benchmark == "medqa" else re.I
    )  # MedQA letters are case-sensitive ("answer is a 45-year-old")
    marker = re.compile(rf"(?i:final\s+answer|answer)\s*(?i:is|:|-|=)?\s*:?\s*\(?\b({lab})\b\)?", flags)
    found = [_canon(benchmark, m.group(1)) for m in marker.finditer(t2)]
    if found:
        if len(set(found)) == 1:
            return ParseResult(found[0], "parsed", "conservative:marker", th)
        return ParseResult(None, "ambiguous", "conservative:marker", th)
    bare = re.fullmatch(rf"\(?\s*({lab})\s*\)?\s*\.?", t2.strip(), flags)
    if bare:
        return ParseResult(_canon(benchmark, bare.group(1)), "parsed", "conservative:bare", th)
    return ParseResult(None, "no_match", "conservative", th)


def parse_exploratory(text, benchmark, options: dict | None = None):
    r = parse_conservative(text, benchmark)
    if r.status in ("parsed", "empty", "ambiguous"):  # never override explicit conflicting markers
        return ParseResult(r.label, r.status, "exploratory<" + r.rule, r.think_block_stripped)
    t, th = _prep(text)
    t2 = MD_RE.sub("", t)
    lines = [ln.strip() for ln in t2.splitlines() if ln.strip()]
    lab = "|".join(_labels(benchmark))
    flags = 0 if benchmark == "medqa" else re.I
    if lines:
        toks = {
            _canon(benchmark, m.group(1))
            for m in re.finditer(rf"(?<![A-Za-z])({lab})(?![A-Za-z])", lines[-1], flags)
        }
        if len(toks) == 1:
            return ParseResult(toks.pop(), "parsed", "exploratory:last_line_label", th)
    if benchmark == "medqa" and options:
        low = t2.lower()
        hits = [k for k, v in options.items() if v.strip() and v.strip().lower() in low]
        if len(hits) == 1:
            return ParseResult(hits[0], "parsed", "exploratory:option_text", th)
        if len(hits) > 1:
            return ParseResult(None, "ambiguous", "exploratory:option_text", th)
    return ParseResult(None, r.status, "exploratory", th)


def parse_all(text, benchmark, options=None) -> dict:
    return {
        "strict": parse_strict(text, benchmark).to_dict(),
        "conservative": parse_conservative(text, benchmark).to_dict(),
        "exploratory": parse_exploratory(text, benchmark, options).to_dict(),
    }
