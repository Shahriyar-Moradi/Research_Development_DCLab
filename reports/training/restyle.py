"""Give a training report the shared look of report_style.css, and print its PDF.

    python reports/training/restyle.py reports/training/2026-12-03_round1_report_02.html [--pdf]

It changes only the page's frame, never its words: the style is copied in (so the page and its PDF stand alone), the
title and subtitle become a cover, a contents list is built from the h2 headings, a heading's number becomes a badge,
every table gets a rounded frame, and a footer is added. A page already restyled is first taken back to its words, so
running it again after a change to the style is safe.
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">\n'
         '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;650;700;750&amp;'
         'family=JetBrains+Mono:wght@400;600&amp;display=swap" rel="stylesheet">')
MARK = '<meta name="report-style" content="v2">'


def slug(text: str, seen: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", html.unescape(re.sub(r"<[^>]+>", "", text)).lower()).strip("-")[:48] or "s"
    name, n = base, 2
    while name in seen:
        name, n = f"{base}-{n}", n + 1
    seen.add(name)
    return name


def restyle(page: str, css: str) -> str:
    # The words of a page restyled before: drop the frame this script added.
    if MARK in page:
        page = re.sub(r'<header class="hero">.*?<h1>(.*?)</h1>\s*<p class="sub">(.*?)</p>\s*</div>\s*</header>\s*'
                      r'<main>\s*<div class="sheet">', r'<main>\n\n<h1>\1</h1>\n<p class="sub">\2</p>', page, flags=re.S)
        page = re.sub(r'<nav class="toc">.*?</nav>\s*', "", page, flags=re.S)
        page = re.sub(r'<h2 id="[^"]*">(?:<span class="no">([^<]*)</span>)?', lambda m: "<h2>" + (m.group(1) + ". " if m.group(1) else ""), page)
        page = re.sub(r'<div class="tw">(<table.*?</table>)</div>', r"\1", page, flags=re.S)
        page = re.sub(r'\s*<footer class="foot">.*?</footer>\s*</div>\s*</main>', "\n\n</main>", page, flags=re.S)
        page = page.replace(MARK + "\n", "").replace(FONTS + "\n", "")

    page = re.sub(r"<style>.*?</style>", lambda _: f"{MARK}\n{FONTS}\n<style>\n{css}</style>", page, count=1, flags=re.S)

    title = re.search(r"<title>(.*?)</title>", page).group(1)
    report = re.search(r"Report (\d+)", title)
    rnd = re.search(r"Round (\d+)", title)
    head = re.search(r"<main>\s*<h1>(.*?)</h1>\s*<p class=\"sub\">(.*?)</p>", page, flags=re.S)
    h1, sub = head.group(1), head.group(2)
    eyebrow = (f'<div class="eyebrow">DCLab R&amp;D · Training Round {rnd.group(1) if rnd else ""}'
               f'<span class="pill">Report {report.group(1) if report else ""}</span></div>')
    cover = (f'<header class="hero">\n<div class="in">\n{eyebrow}\n<h1>{h1}</h1>\n<p class="sub">{sub}</p>\n</div>\n'
             f'</header>\n<main>\n<div class="sheet">')
    page = page[:head.start()] + cover + page[head.end():]

    seen: set[str] = set()
    toc: list[tuple[str, str, str]] = []

    def heading(m: re.Match) -> str:
        text = m.group(1)
        num = re.match(r"(Step \d+|\d+)\.\s+", text)
        label = num.group(1) if num else ""
        rest = text[num.end():] if num else text
        anchor = slug(rest, seen)
        toc.append((anchor, label.replace("Step ", ""), rest))
        badge = f'<span class="no">{label}</span>' if label else ""
        return f'<h2 id="{anchor}">{badge}{rest}</h2>'

    page = re.sub(r"<h2>(.*?)</h2>", heading, page)
    items = "\n".join(f'<li><a href="#{a}"><span class="tn">{n or "·"}</span><span>{t}</span></a></li>' for a, n, t in toc)
    nav = f'<nav class="toc">\n<div class="t">In this report</div>\n<ol>\n{items}\n</ol>\n</nav>\n\n'
    first = page.find("<h2 ")
    page = page[:first] + nav + page[first:]

    page = re.sub(r"(<table.*?</table>)", r'<div class="tw">\1</div>', page, flags=re.S)
    date = re.search(r"(\d{1,2} \w+ \d{4})", sub)
    # a page may say what its numbers are (report 4 scores test rows); otherwise the first reports' line
    own = re.search(r'<meta name="report-foot" content="([^"]*)">', page)
    footnote = own.group(1) if own else "dev scores only, no sealed set used"
    foot = (f'<footer class="foot"><span>DCLab R&amp;D · {html.unescape(title).replace("&", "&amp;")}</span>'
            f'<span>{date.group(1) if date else ""} · {footnote}</span></footer>')
    page = re.sub(r"\s*</main>", f"\n\n{foot}\n</div>\n</main>", page, count=1)
    return page


def pdf(path: Path) -> None:
    out = path.with_suffix(".pdf")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                    f"--print-to-pdf={out}", path.as_uri()], check=True, capture_output=True)
    print(f"wrote {out}")


def main(argv: list[str]) -> None:
    css = (HERE / "report_style.css").read_text()
    for name in [a for a in argv if not a.startswith("--")]:
        path = Path(name).resolve()
        path.write_text(restyle(path.read_text(), css))
        print(f"restyled {path.name}")
        if "--pdf" in argv:
            pdf(path)


if __name__ == "__main__":
    main(sys.argv[1:])
