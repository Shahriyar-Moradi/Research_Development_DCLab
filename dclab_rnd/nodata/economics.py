"""The numbers of a solution written without data: code owns them.

Two rules (the no-data plan of 2026-11-16):

- a number is the person's own, or it is a sum of the person's numbers that code has checked;
- a sum is written out where it is used (``90 / 2,400 = 3.75%``), so a reader and code can check it.

``known(words)`` writes the standard sums of a decision (what one action costs against what it gains, how many cases a
period holds) from the numbers the person stated, never from a default. ``verify(text, sources)`` reads every sum a text
writes: one whose operands are sourced and whose arithmetic is right becomes a source itself; a wrong one is reported.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

from dclab_rnd import cited

# a space belongs to a number only after its currency mark or before its % (the review of 2026-12-08: optional spaces on
# both sides of an operator made a long line take seconds to read)
_NUM = r"(?:[−–-](?=[$€£]?\d))?(?:[$€£]\s?)?(?:[−–-](?=\d))?\d[\d,]*(?:\.\d+)?(?:\s?%)?"  # a minus written against its number is its sign (HAB-072: "50,000 × −1.30")
_UNIT = r"(?:\s(?!x\s)[^\W\d_]{2,}){0,2}"  # "2,400 members × €45": a word or two naming what a number counts
_OP = r"(?:\s*[/÷×*]\s*|\s+[x+\-−–]\s+)"
# a bracket holds a sum, one bracket deep inside another at most: "80 / (12% × 1,600)" (HAB-073), "50,000 × (1.5% × (180 - 4))"
_INNER = rf"\(\s*{_NUM}(?:{_UNIT}{_OP}{_NUM})+\s*\)"
_BRACKET = rf"\(\s*(?:{_NUM}|{_INNER})(?:{_UNIT}{_OP}(?:{_NUM}|{_INNER}))+\s*\)"
_ATOM = rf"(?:{_NUM}|{_BRACKET}|\(\s*{_NUM}\s*\))"  # "50,000 × (−1.30)" (the third review)
_EXPR = rf"(?:{_ATOM}(?:{_UNIT}{_OP}{_ATOM}){{1,40}}|{_BRACKET})"  # bounded: a long line is read in a bounded time
SUM = re.compile(rf"(?<![\w.])({_EXPR}){_UNIT}\s*(?:=|≈)\s*(?:about\s+|roughly\s+|around\s+)?\**({_NUM})\**(?![\w])")
# a sum with its working shown: "180 × 1.5% − 4 = 2.70 − 4 = −1.30" (HAB-072: read as "… = 2.70" and called wrong)
# the third review: any number of steps, and a step that only restates a value ("4 / 180 = 0.022 = 2.2%")
_EQ = r"\s*(?:=|≈)\s*(?:about\s+|roughly\s+|around\s+)?"
CHAIN = re.compile(rf"(?<![\w.])({_EXPR}){_UNIT}{_EQ}((?:(?:{_EXPR}|{_NUM}){_UNIT}{_EQ}){{1,8}})({_NUM})(?![\w])")
WHOLE = "100%"  # the whole: "100% − 1.5% = 98.5%" states nothing nobody gave
# the same sum written the other way round: "3.75% (90 / 2,400)"
AFTER = re.compile(rf"(?<![\w.])({_NUM})\**\s*\(\s*({_EXPR})\s*\)")
_TOKEN = re.compile(rf"({_NUM})|([/÷×*x+\-−–()])")
_BOLD = re.compile(r"\*\*(?=[−–-]?[$€£]?\d)|(?<=[\d%])\*\*")
_LIST_MARK = re.compile(r"^(\s*(?:[-*+]\s+)?(?:\*\*)?)\d+[.)](?=(?:\*\*)?\s)", re.M)  # "11. " at a line's start numbers a step: it states nothing


def unmarked(text: str) -> str:
    """The text without the numbers that only number its list items, and with Persian number marks read as marks."""
    from dclab_rnd import cited as _cited

    text = _LIST_MARK.sub(r"\1", _cited.marks(str(text or "")))
    # bold around a number is not part of it: "= **98.5%** × 50,000 = 49,250" is one sum (the second review)
    return _BOLD.sub("", text)


def _value(token: str) -> tuple[float, bool]:
    """A written number as a value: 8% is 0.08; says whether it was a share."""
    share = token.strip().endswith("%")
    bare = re.sub(r"[$€£,%\s]", "", token).replace("−", "-").replace("–", "-")
    return (float(bare) / 100.0 if share else float(bare)), share


# what a value is, so "180 × 1.5% = 270%" is not read as 2.7 (the second review). The kinds only ever refuse a % where the
# value cannot be a share: money, or a share of a count that comes to more than the whole (the third review: anything
# stricter failed right sums such as "50,000 / 30 × 1.5% = 25" and "24 × 3.75% = 90%")
COUNT, SHARE, EITHER, MONEY = "count", "share", "either", "money"


def _times(a: tuple[float, str], b: tuple[float, str]) -> str:
    """The kind of a product: money times anything is money; share × share a share; a share of a count is a count when
    it comes to more than one whole, else either ("3 × 5% = 15%", "24 × 3.75% = 90%", "50,000 × 1.5% = 750")."""
    (x, k), (y, l) = a, b
    if MONEY in (k, l):
        return MONEY
    if k == l:
        return k
    if EITHER in (k, l):
        return EITHER if SHARE in (k, l) else COUNT
    return COUNT if abs(x * y) > 1 + 1e-9 else EITHER


def _divide(a: tuple[float, str], b: tuple[float, str]) -> str:
    k, l = a[1], b[1]
    if k == MONEY:
        return EITHER if l == MONEY else MONEY  # €15 / €900 is a rate; €900 / 12 is money
    if l == MONEY or EITHER in (k, l) or k == l:
        return EITHER
    return k  # a count over a share is a count, a share over a count a share


def _plus(a: tuple[float, str], b: tuple[float, str]) -> str:
    k, l = a[1], b[1]
    if MONEY in (k, l):
        return MONEY
    return l if k == EITHER else k if l in (EITHER, k) else EITHER


def _fits(kind: str, shown: str) -> bool:
    """A written number can be this value: a share is written with %, a count or money without; a rate either way."""
    return kind == EITHER or (kind == SHARE) == str(shown).strip().endswith("%")


def _kind_of(token: str) -> tuple[float, str]:
    value, share = _value(token)
    if re.search(r"[$€£]", token):
        return value, MONEY
    if share:
        return value, SHARE
    return value, EITHER if value and abs(value) < 1 else COUNT  # "0.022" may restate 2.2%


def _key(token: str) -> str:
    return re.sub(r"[\s,]", "", str(token)).replace("−", "-").replace("–", "-")


def _evaluate(expression: str, steps: list[tuple[float, str]] | None = None,
              exact: Mapping[str, float] | None = None) -> tuple[float, str]:
    """The value of ``a op b op c`` and its kind: multiplication and division before addition and subtraction; a bracket
    first. ``steps`` collects the value and kind of every bracket and every product or quotient on the way: the only
    numbers a sum's working may hold besides sourced ones."""
    exact = exact or {}
    items: list[Any] = [(lambda v: (exact.get(_key(number), v[0]), v[1]))(_kind_of(number)) if number
                        else {"÷": "/", "×": "*", "x": "*", "−": "-", "–": "-"}.get(op, op)
                        for number, op in _TOKEN.findall(expression)]

    def flat(parts: list[Any]) -> tuple[float, str]:
        terms: list[Any] = [parts[0]]
        for op, value in zip(parts[1::2], parts[2::2]):  # first pass: * and /
            if op == "*":
                terms[-1] = (terms[-1][0] * value[0], _times(terms[-1], value))
            elif op == "/":
                terms[-1] = (terms[-1][0] / value[0], _divide(terms[-1], value))
            else:
                terms += [op, value]
            if steps is not None and op in ("*", "/"):
                steps.append(terms[-1])
        total = terms[0]
        for op, value in zip(terms[1::2], terms[2::2]):
            total = (total[0] + value[0] if op == "+" else total[0] - value[0], _plus(total, value))
        if steps is not None:
            steps.append(total)
        return total

    while "(" in items:  # the innermost bracket becomes its value
        close = items.index(")")
        open_ = max(i for i in range(close) if items[i] == "(")
        items[open_:close + 1] = [flat(items[open_ + 1:close])]
    if ")" in items or not items or any(isinstance(v, str) for v in items[0::2]) or any(not isinstance(v, str) for v in items[1::2]):
        raise ValueError("not a sum")
    return flat(items)


def _compute(expression: str, steps: list[float] | None = None) -> float:
    """The value of a sum (see ``_evaluate``)."""
    kept: list[tuple[float, str]] = []
    value = _evaluate(expression, kept)[0]
    if steps is not None:
        steps += [v for v, _ in kept]
    return value


def _close(computed: float, shown: str) -> bool:
    """The written result is the computed one, to the digits it shows (and never further off than one part in a hundred)."""
    value, share = _value(shown)
    bare = re.sub(r"[$€£,%\s]", "", shown).lstrip("−–-")
    decimals = len(bare.split(".")[1]) if "." in bare else 0
    step = 0.5 * 10 ** (-decimals) / (100.0 if share else 1.0)
    return abs(computed - value) <= step + 1e-12  # exactly the rounding its own digits allow: "= 108,900" is not 108,000


def _sourced(token: str, allowed: set[str]) -> bool:
    """An operand is the person's, or an earlier checked result. A small number is no exception: "9 / 10 = 90%" would turn
    any invented share into a checked one (the review of 2026-11-16). The whole (100%) is an operand of its own: see
    ``_operands``. A person's share written as a fraction is still theirs: "0.05 × 10,000 = 500" for their 5% (HAB-072)."""
    if bool(cited.numbers(token)) and not (cited.numbers(token) - allowed):
        return True
    bare = re.sub(r"[,\s]", "", token)
    if re.fullmatch(r"0?\.\d+", bare):  # no sign, no currency: the person gave neither
        shares = {float(n[:-1]) for n in allowed if re.fullmatch(r"\d+(?:\.\d+)?%", n)}
        return any(abs(float(bare) * 100 - v) < 1e-9 for v in shares)
    return False


def _operands(expression: str) -> list[tuple[str, bool]]:
    """Each number of a sum, and whether it is the whole taken away from ("100% − 1.5%", "(100% − 8%) × 2,400"): the
    only place 100% needs no source. "100% + 100% = 200%" or "50,000 + 100%" gives it no such pass (the second review)."""
    tokens = _TOKEN.findall(expression)
    out = []
    for i, (number, _) in enumerate(tokens):
        if not number:
            continue
        before = tokens[i - 1][1] if i else "("
        after = tokens[i + 1][1] if i + 1 < len(tokens) else ""
        out.append((number, re.sub(r"\s", "", number) == WHOLE and before == "(" and after in ("-", "−", "–")))
    return out


def verify(text: str, sources: Iterable[str]) -> dict[str, list[Any]]:
    """Every sum the text writes. ``verified``: its text, when every operand is sourced (the person's words, an earlier
    verified sum, a bare count up to ten) and the arithmetic is right: its result is then a source. ``wrong``: the
    arithmetic is not right. ``unsourced``: an operand nobody gave."""
    sources = list(sources)
    allowed: set[str] = set().union(*(cited.numbers(s, source=True) for s in sources)) if sources else set()
    out: dict[str, list[Any]] = {"verified": [], "wrong": [], "unsourced": [], "checked": []}
    text = unmarked(text)
    chains = [(m.start(), m.end(), m) for m in CHAIN.finditer(text)]
    inside = lambda at: any(a <= at < b for a, b, _ in chains)  # noqa: E731 - a part of a chain is checked with the chain
    found = sorted([(m.start(), m.group(1), m.group(2), m.group(0).strip(), None) for m in SUM.finditer(text) if not inside(m.start())]
                   + [(m.start(), m.group(2), m.group(1), m.group(0).strip(), None) for m in AFTER.finditer(text) if not inside(m.start())]
                   + [(a, m.group(1), m.group(3), m.group(0).strip(), m) for a, _, m in chains], key=lambda f: f[0])
    whole_given = bool(cited.numbers(WHOLE) <= allowed)  # 100% is a source only when the person said it
    given, exact = set(allowed), {}  # the person's own numbers; each checked result's exact value

    def check(expression: str, shown: str, whole: str, workings: Sequence[str] = ()) -> bool:
        nonlocal allowed
        expression = _bare(expression)
        steps: list[tuple[float, str]] = []
        loose: list[str] = []
        try:
            computed, kind = _evaluate(expression, steps)
            true_value = _evaluate(expression, exact=exact)[0]  # with each checked result it uses at its exact value
            done = []
            for working in workings:
                # the working may hold only sourced numbers and the values of the steps before it, of the same kind (the
                # review: "= 2.70 - 104 + 100 = -1.30" let an invented 104 pass because the working still came to the
                # result; the second: 270% is not the count 2.7; the fourth: never its own steps, or "(104)" approves 104)
                loose += [n.strip() for n, free in _operands(_bare(working)) if not free and not _sourced(n, allowed)
                          and not any((_close(v, n) or _close(-v, n)) and _fits(k, n) for v, k in steps)]
                done.append((working, _evaluate(_bare(working), more := [])))
                steps += more
        except (ValueError, ZeroDivisionError, IndexError):
            out["wrong"].append({"sum": whole, "why": "it cannot be computed"})
            return False
        loose = [o.strip() for o, free in _operands(expression) if not free and not _sourced(o, allowed)] + loose
        if loose:
            out["unsourced"].append({"sum": whole, "operands": loose})
            return False
        # a result rounded to nothing is no result: "4 / 50,000 = 0%" would make "fraud falls to 0%" a checked claim
        if not _close(computed, shown) or not _fits(kind, shown) or (_value(shown)[0] == 0 and computed != 0):
            out["wrong"].append({"sum": whole, "why": f"it comes to {_show(computed, '%' if kind == SHARE else '')}"})
            return False
        # a rounded result carried on is no licence to drift: "4 × 1.5% = 0.1 × 50,000 = 5,000" is 3,000 (the fourth review)
        if true_value != computed and abs(_value(shown)[0] - true_value) > 0.02 * abs(true_value) and not _close(true_value, shown):
            out["wrong"].append({"sum": whole, "why": f"with the exact value of what it builds on it comes to {_show(true_value, '%' if kind == SHARE else '')}"})
            return False
        for _, (value, its) in done:  # every step of the working must come to the same ("= 2.2% = 0.022" restates a rate)
            if not (_close(value, shown) and (_fits(its, shown) or _fits(kind, shown))):
                out["wrong"].append({"sum": whole, "why": f"its working comes to {_show(value, '%' if its == SHARE else '')}"})
                return False
        # a checked sum becomes a source of the text; the whole (100%) taken away from in it does not, unless the person
        # said it (the review); a sum that comes to the whole ("60% + 40% = 100%") makes it a source (the second review)
        result_whole = cited.numbers(shown) == cited.numbers(WHOLE)
        keep_whole = whole_given or result_whole
        out["verified"].append(whole if keep_whole else re.sub(r"100\s?%", "the whole", whole))
        if not keep_whole:
            out["checked"].append(whole)  # as written: where the text holds it, its 100% is part of a sum, not a claim
        allowed |= cited.numbers(whole, source=True) - (set() if keep_whole else cited.numbers(WHOLE))
        if not (cited.numbers(shown) <= given):  # a result the person did not give: later sums use its exact value
            exact[_key(shown)] = true_value
        return True

    for _, expression, shown, whole, chain in found:
        if chain is None:
            check(expression, shown, whole)
            continue
        for sum_ in _runs(text, chain):
            if not check(*sum_):
                break  # a later sum starts from this one's result: it has no source now
    return out


def _runs(text: str, chain: re.Match) -> list[tuple[str, str, str, list[str]]]:
    """A chain cut into its sums, each (expression, result, its text as written, its working). "50,000 × 1.5% = 750 × 180
    = 135,000" is two sums one after the other (the review); "50,000 × (2.70 − 4) = 50,000 × −1.30 = −65,000" is one sum
    and its working; "4 / 180 = 0.022 = 2.2%" one sum whose working restates its value (the third review)."""
    cuts = [chain.start(1)]
    for eq in re.finditer(_EQ, text[chain.start(1):chain.start(3)]):
        cuts += [chain.start(1) + eq.start(), chain.start(1) + eq.end()]
    cuts.append(chain.end())
    parts = [(cuts[i], cuts[i + 1]) for i in range(0, len(cuts), 2)]  # each step: (start, end) in the text
    out: list[tuple[str, str, str, list[str]]] = []
    start, working = 0, []
    try:
        value = _compute(_bare(text[slice(*parts[0])]))
    except (ValueError, ZeroDivisionError, IndexError):
        value = None
    for i in range(1, len(parts) - 1):
        piece = text[slice(*parts[i])]
        first = next((t for t in _TOKEN.finditer(piece) if t.group(1)), None)
        restated = first is not None and not piece[first.end(1):].strip(" " + "".join(c for c in piece if c.isalpha()))
        if first is not None and value is not None and not restated and _close(value, first.group(1)):
            end = parts[i][0] + first.end(1)
            out.append((text[slice(*parts[start])], first.group(1), text[parts[start][0]:end].strip(), working))
            start, working = i, []
            try:
                value = _compute(_bare(piece))
            except (ValueError, ZeroDivisionError, IndexError):
                value = None
        else:
            working.append(piece)
    out.append((text[slice(*parts[start])], chain.group(3), text[parts[start][0]:chain.end()].strip(), working))
    return out


def _bare(expression: str) -> str:
    """The sum without the words naming what its numbers count ("2,400 members × €45")."""
    return re.sub(r"(?<=[\d%)])\s[^\W\d_]{2,}(?:\s[^\W\d_]{2,})?(?=\s*[/÷×*+\-−–]|\s+x\s)", "", str(expression))


def _show(value: float, like: str = "") -> str:
    """A computed value written plainly: a share as a percent with at most two decimals, a count with separators."""
    if like.strip().endswith("%"):
        return f"{round(value * 100, 2):g}%"
    return f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value) < 1000 and value != int(value) else f"{round(value):,}"


def stated(words: str) -> dict[str, float]:
    """The decision's inputs the person stated in digits (how many cases a period holds, how often the outcome happens,
    what one action costs, what one caught case is worth), read by the rules of the first no-data design; an input they
    did not state is left out, never filled with a default."""
    from dclab_rnd.draft import no_data

    try:
        inputs = no_data.compute_decision_economics(str(words or "")).get("inputs") or {}
    except Exception:  # noqa: BLE001 - a reading that fails is a person who stated nothing the rules can read
        return {}
    given = set(cited.numbers(str(words or ""), source=True))
    out: dict[str, float] = {}
    for name in ("monthly_volume", "base_rate", "action_cost", "value_per_positive"):
        value = inputs.get(name)
        if value is None or inputs.get(f"{name}_assumed", True):
            continue
        shown = f"{round(float(value) * 100, 4):g}%" if name == "base_rate" else f"{float(value):g}"
        if cited.numbers(shown) - given:  # read by the rules, yet not a number in the person's words: not theirs
            continue
        out[name] = float(value)
    return out


def known(words: str) -> list[dict[str, str]]:
    """The sums code can write from the person's stated inputs alone, each with what it means. Nothing is assumed: a sum
    whose inputs were not both stated is not written."""
    s = stated(words)
    sums: list[dict[str, str]] = []
    count = lambda v: f"{v:,.0f}" if v == int(v) else f"{v:,.2f}"  # noqa: E731
    share = lambda v: f"{round(v * 100, 2):g}%"  # noqa: E731
    cost, value, volume, rate = s.get("action_cost"), s.get("value_per_positive"), s.get("monthly_volume"), s.get("base_rate")
    if cost and value:
        sums.append({"sum": f"{count(cost)} / {count(value)} = {share(cost / value)}",
                     "means": "the cost of one action against the value of one case it catches: the share of actions that must "
                              "succeed for acting to pay, if a caught case always brings its whole value"})
    if volume and rate:
        sums.append({"sum": f"{count(volume)} × {share(rate)} = {count(volume * rate)}",
                     "means": "how many cases with the outcome the stated volume holds at the stated rate"})
    if volume and cost:
        sums.append({"sum": f"{count(volume)} × {count(cost)} = {count(volume * cost)}", "means": "what acting on every case would cost"})
    if volume and rate and value:
        sums.append({"sum": f"{count(volume)} × {share(rate)} × {count(value)} = {count(volume * rate * value)}",
                     "means": "the most that could be gained if every case with the outcome were caught and the action always worked"})
    return sums


def masked(text: str, found: Mapping[str, list[Any]]) -> str:
    """The text with the whole (100%) inside each of its checked sums read as words: there it is part of a sum, while the
    same 100% said on its own is a claim like any other number."""
    text = unmarked(text)
    for whole in found.get("checked") or []:
        text = text.replace(whole, re.sub(r"100\s?%", "the whole", whole))
    return text


def unsaid(text: str, sources: Iterable[str]) -> list[str]:
    """The numbers a text states that neither a source nor a verified sum of its own holds. The number of a list item
    ("11. Call the members") is not a statement."""
    sources = list(sources)
    found = verify(text, sources)
    return cited.unsaid(masked(text, found), [*sources, *found["verified"]])


def as_sources(sums: Iterable[Mapping[str, str] | str]) -> list[str]:
    return [s if isinstance(s, str) else str(s.get("sum") or "") for s in sums]
