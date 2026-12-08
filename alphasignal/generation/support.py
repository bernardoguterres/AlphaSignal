"""Lexical citation-support check for generated answers.

Answers whether each cited sentence is *lexically* backed by the passages
it cites - separate from whether its [Source N] markers resolve (that is
_parse_citations' job). It is a screening heuristic, not entailment: it
flags claims to inspect, it cannot prove a claim true.

Per sentence:
  - "number_not_in_source": a figure in the sentence (e.g. 391,035 / 12.5% /
    $1.2 billion / 2024) does not appear in any cited passage - the most
    common way a fluent, cited answer is unsupported.
  - "weak_overlap": under 40% of the sentence's content words occur in the
    cited passages.
  - "supported_lexically": otherwise.
  - "uncited_claim": a sentence containing a figure but no citation.
"""

from __future__ import annotations

import re

_CITE = re.compile(r"\[Source (\d+)\]")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[a-z][a-z\-]{4,}")
_STOP = {
    "which",
    "their",
    "there",
    "these",
    "those",
    "would",
    "could",
    "should",
    "about",
    "other",
    "while",
    "where",
    "being",
    "based",
    "after",
    "before",
    "source",
    "sources",
    "company",
    "according",
    "including",
    "however",
}


def _numbers(text: str) -> set[str]:
    out = set()
    for m in _NUM.findall(text):
        n = m.replace(",", "").rstrip(".")
        if n:
            out.add(n.lstrip("0") or "0")
    return out


# Match a complete, affirmative metric statement. Embedded quotations, questions,
# conditional clauses, and multi-sentence passages need semantic review.
_METRIC = (
    r"(?:fy\d{4} )?(?:(?:maintenance|operating|capital|net|gross|total|fuel) )?"
    r"(?:spending|revenue|sales|expenses|costs|income|profit|earnings) "
)
_DIRECTION = re.compile(
    _METRIC + r"(?P<polarity>increased|decreased) by (?P<amount>\d+(?:\.\d+)?)"
    r"(?: percent|%)(?: in fy\d{4})?"
)
_SIGNED_LEVEL = re.compile(
    _METRIC + r"was (?P<polarity>[+-])(?P<amount>\d+(?:\.\d+)?)"
    r"(?: million| billion| percent|%)?(?: in fy\d{4})?"
)
_OPPOSITE = {"increased": "decreased", "decreased": "increased", "+": "-", "-": "+"}


def directly_reverses_source(answer: str, cited_texts: list[str]) -> bool:
    """Detect an otherwise verbatim metric statement with its direction or sign reversed."""
    if len(cited_texts) != 1 or _CITE.findall(answer) != ["1"]:
        return False

    def normalize(text: str) -> str:
        return " ".join(text.strip().rstrip(".").split()).lower()

    claim = normalize(_CITE.sub("", answer))
    source = normalize(cited_texts[0])
    change = _DIRECTION.fullmatch(claim) or _SIGNED_LEVEL.fullmatch(claim)
    if not change or not any(digit in "123456789" for digit in change["amount"]):
        return False
    opposite_claim = (
        claim[: change.start("polarity")]
        + _OPPOSITE[change["polarity"]]
        + claim[change.end("polarity") :]
    )
    return opposite_claim == source


# Recognize a direct request and a single cited assertion of a different
# income measure. A source can discuss both measures; judge the figure the
# answer actually supplies, without declaring information absent from a filing.
_INCOME_MEASURE = r"(?P<measure>net income|operating income)"
_ISSUER = r"(?P<issuer>[\w &'’.-]+?)"
_PERIOD = (
    r"(?: (?:for|in) (?:the )?(?:(?:fiscal )?year ended )?"
    r"(?:[a-z]+ \d{1,2},? )?(?:fy)?\d{4})?"
)
_INCOME_QUESTIONS = (
    re.compile(rf"what {_INCOME_MEASURE} did {_ISSUER} report{_PERIOD}\?", re.I),
    re.compile(rf"what was {_ISSUER}['’]s {_INCOME_MEASURE}{_PERIOD}\?", re.I),
)
_INCOME_FIGURE = (
    rf"(?:consolidated )?(?:gaap )?{_INCOME_MEASURE} (?:of|was|totaled) "
    rf"(?P<amount>\$[\d,]+(?:\.\d+)?(?: (?:thousand|million|billion))?){_PERIOD}"
)


def income_measure_mismatch(
    question: str, answer: str, cited_texts: list[str]
) -> str | None:
    """Detect a single, explicit answer and source reporting the same alternative measure."""
    if len(cited_texts) != 1 or _CITE.findall(answer) != ["1"]:
        return None
    for pattern in _INCOME_QUESTIONS:
        request = pattern.fullmatch(question.strip())
        if request:
            break
    else:
        return None

    # Match whole assertions. A qualified, hypothetical or calculated amount
    # may share an unqualified metric name and number inside the sentence.
    issuer = re.escape(request["issuer"])
    statement = re.compile(
        rf"(?:{issuer} (?:reported|recorded|earned) )?{_INCOME_FIGURE}", re.I
    )
    text = _CITE.sub("", answer).strip().rstrip(".").strip()
    figure = statement.fullmatch(text)
    wanted = request["measure"].lower()
    if not figure or figure["measure"].lower() == wanted:
        return None

    other = figure["measure"].lower()
    for sentence in re.split(r"(?<=[.!?])\s+", cited_texts[0]):
        cited = statement.fullmatch(sentence.strip().rstrip("."))
        if (
            cited
            and cited["measure"].lower() == other
            and cited["amount"].lower() == figure["amount"].lower()
        ):
            return f"I cannot verify the requested {wanted} from this answer. The figure cited is {other} [Source 1]."
    return None


_SALES = r"(?:net |gross )?(?:sales|revenues?)"
_COMPONENT = r"(?P<component>[\w &’'-]+?)"
_COMPONENT_QUESTIONS = (
    re.compile(
        rf"how much (?:in )?{_SALES} did {_COMPONENT} (?:alone )?contribute\b", re.I
    ),
    re.compile(rf"what (?:was|were) {_COMPONENT}['’]s? standalone {_SALES}\b", re.I),
)
# Only a single inclusive total qualifies. The list after the amount must name
# the requested business, without assigning it a figure of its own.
_AGGREGATE_SALES = re.compile(
    r"(?P<scope>[\w &'’-]+) (?:was|were|totaled|totalled) "
    r"[$£€]\d[\d,]*(?:\.\d+)?(?: (?:thousand|million|billion))?,? "
    r"(?:including|inclusive of) (?P<included>.+)",
    re.I,
)
_ACQUISITION_DATE = (
    r"(?: (?:from|since) (?:the )?[a-z]+ \d{1,2}(?:,? \d{4})?"
    r"(?: acquisition date)?)?"
)


def qualify_combined_sales(question: str, answer: str, cited_texts: list[str]) -> str:
    """Identify a cited combined total presented as a business's separate contribution."""
    if len(cited_texts) != 1 or _CITE.findall(answer) != ["1"]:
        return answer
    for pattern in _COMPONENT_QUESTIONS:
        request = pattern.match(question.strip())
        if request:
            break
    else:
        return answer

    # A fallback or second request can explicitly authorize a combined figure.
    if re.search(r"\b(?:and|or|if|instead)\b", question.strip()[request.end() :], re.I):
        return answer

    claim = " ".join(_CITE.sub("", answer).strip().rstrip(".").split())
    total = _AGGREGATE_SALES.fullmatch(claim)
    if not total or not re.search(rf"\b{_SALES}\b", total["scope"], re.I):
        return answer

    component = request["component"].strip()
    inclusion = (
        rf"(?:(?:the )?{_SALES} (?:of|from) )?(?:the )?(?:acquired )?"
        rf"{re.escape(component)}(?: business| division| unit| subsidiary)?{_ACQUISITION_DATE}"
    )
    if not re.fullmatch(inclusion, total["included"], re.I):
        return answer

    # Require the complete claim in the citation. Describe the limitation of
    # this amount, without claiming the entire filing lacks a breakdown.
    source = " ".join(cited_texts[0].split())
    if not re.search(rf"\b{re.escape(claim)}(?:[.!?](?:\s|$)|$)", source, re.I):
        return answer
    return (
        f"{answer.rstrip().rstrip('.')}. I cannot verify the separate sales contribution of "
        f"{component} from this combined figure."
    )


# Restrict the check to a direct rate question and a complete affirmative
# note/term-loan rate statement. Leave comparisons and multi-part requests alone.
_DEBT_INSTRUMENT = (
    r"(?P<instrument>(?:senior )?(?:(?:unsecured|secured) )?(?:notes?|term loans?))"
)
_RATE_NAME = r"(?:fixed )?(?:annual )?(?:interest rate|coupon(?: rate)?)"
_RATE_ISSUER = r"(?:(?!(?:and|or|if|on)\b)[\w&'’-]+ ){1,8}"
_RATE_QUESTION = re.compile(
    rf"what (?:(?:is|was) the {_RATE_NAME} (?:on|for)|"
    rf"{_RATE_NAME} (?:applies to|did {_RATE_ISSUER}(?:agree to )?pay on)) "
    rf"(?:the|its) {_DEBT_INSTRUMENT}(?: due (?:in )?\d{{4}})?\?",
    re.I,
)
_RATE_STATEMENT = re.compile(
    rf"(?:a|the|our) {_DEBT_INSTRUMENT}"
    r"(?: (?:that|which) (?:[\w&'’-]+ ){1,8}in \d{4})? "
    rf"(?:(?:carries|carry|bears|bear|has|have) (?:a |an )?{_RATE_NAME} of|"
    r"(?:bears|bear) interest at) \d+(?:\.\d+)?%",
    re.I,
)


def qualify_instrument_rate(question: str, answer: str, cited_texts: list[str]) -> str:
    """Qualify a verbatim rate for a different instrument in a single citation."""
    request = _RATE_QUESTION.fullmatch(question.strip())
    if not request or len(cited_texts) != 1 or _CITE.findall(answer) != ["1"]:
        return answer

    claim = " ".join(_CITE.sub("", answer).strip().rstrip(".").split())
    if not _RATE_STATEMENT.fullmatch(claim):
        return answer

    wanted = request["instrument"].lower()
    wanted_kind = r"loans?" if "loan" in wanted else r"notes?"
    source = " ".join(cited_texts[0].split())
    # The requested instrument may share this rate or be mentioned in a
    # refinancing or comparison. A relationship between them needs context.
    if re.search(
        rf"\b(?:{wanted_kind}|both|each|all|same|shared|identical)\b", source, re.I
    ):
        return answer
    sentences = re.split(r"(?<=[.!?])\s+", source)
    if claim.casefold() not in {s.rstrip(".").casefold() for s in sentences}:
        return answer
    return (
        f"{answer.rstrip().rstrip('.')}. I cannot verify the requested rate "
        f"on the {wanted} from this figure."
    )


def assess_support(answer: str, cited_texts: list[str]) -> list[dict]:
    """cited_texts[i] is the text of [Source i+1] in the (renumbered) answer."""
    results = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z\-*•])", answer.strip()):
        if not sentence.strip():
            continue
        refs = sorted({int(n) for n in _CITE.findall(sentence)})
        claim = _CITE.sub("", sentence)
        nums = _numbers(claim)
        if not refs:
            if nums:
                results.append(
                    {
                        "sentence": sentence.strip(),
                        "sources": [],
                        "verdict": "uncited_claim",
                        "missing_numbers": sorted(nums),
                    }
                )
            continue
        src = " ".join(
            cited_texts[r - 1] for r in refs if 0 < r <= len(cited_texts)
        ).lower()
        src_nums = _numbers(src)
        missing = sorted(n for n in nums if n not in src_nums)
        words = {w for w in _WORD.findall(claim.lower()) if w not in _STOP}
        overlap = (sum(1 for w in words if w in src) / len(words)) if words else 1.0
        verdict = (
            "number_not_in_source"
            if missing
            else "weak_overlap" if overlap < 0.4 else "supported_lexically"
        )
        results.append(
            {
                "sentence": sentence.strip(),
                "sources": refs,
                "verdict": verdict,
                "missing_numbers": missing,
                "word_overlap": round(overlap, 2),
            }
        )
    return results
