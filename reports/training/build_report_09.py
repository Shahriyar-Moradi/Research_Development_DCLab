"""Report 9, the whole of 2026-12-09, in report 8's v3 look: report_09_body.html (the words) + report_style_v3.css ->
2026-12-09_round1_report_09_day.html and its PDF (headless Chrome). The words are never changed here.

    python3 reports/training/build_report_09.py
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = HERE / "2026-12-09_round1_report_09_day.html"
FONTS = ("https://fonts.googleapis.com/css2?family=Google+Sans+Flex:wght@300..800"
         "&family=Newsreader:ital,opsz,wght@0,6..72,300..600;1,6..72,400"
         "&family=Google+Sans+Code:wght@400;600&family=Vazirmatn:wght@400;600&display=swap")
BREAK = {"the-scoreboard", "each-test", "lessons"}   # these sections start a new page
TOC_NOTE = {
    "the-day": "the result in five sentences",
    "how-to-read": "the task, ROC-AUC, the keep rule",
    "the-scoreboard": "every model on the 55 tables tonight",
    "every-test": "twenty tests from 07:45 to 22:05",
    "each-test": "what each test did and what it means",
    "lessons": "what today taught us",
    "problems": "what broke and how it was fixed",
    "cost": "Vast, Colab, Azure",
    "what-comes": "the next steps",
}


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-")


def build() -> None:
    src = (HERE / "report_09_body.html").read_text()
    cards = src.split("<!--CARDS-->")[1].split("<!--BODY-->")[0].strip()
    body = src.split("<!--BODY-->")[1]

    # numbered section headings, with page breaks for the big sections, and the contents list
    toc, n = [], 0

    def h2(m: re.Match) -> str:
        nonlocal n
        title = m.group(2)
        key = _key(title)
        if "فارسی" in title:
            return f'<h2 class="keep" id="fa">{title}</h2>'
        n += 1
        brk = any(key.startswith(b) for b in BREAK)
        note = next((v for k, v in TOC_NOTE.items() if key.startswith(k)), "")
        toc.append(f'<li>{title}<span>{note}</span></li>')
        return f'<h2{"" if brk else " class=" + chr(34) + "keep" + chr(34)} id="{key}"><span class="no">{n:02d}</span>{title}</h2>'
    body = re.sub(r'<h2([^>]*)>(.*?)</h2>', h2, body)
    body = re.sub(r'(<h2[^>]*id="the-day[^"]*"[^>]*>.*?</h2>\s*)<ol>', r'\1<ol class="answers">', body, count=1, flags=re.S)
    body = body.replace('<h2 class="keep" id="the-day', '<h2 class="keep" style="margin-top:0" id="the-day', 1)

    # verdict words as chips; numeric cells right-aligned in the code font; bold first cells highlight their row
    chips = {"tie": "tie", "drop": "drop", "behind": "drop", "reference": "drop", "reference only": "drop"}
    for word, cls in chips.items():
        body = body.replace(f"<td>{word}</td>", f'<td><span class="tag {cls}">{word}</span></td>')
    body = re.sub(r'<td>drop \(bound below 0\)</td>', '<td><span class="tag drop">drop</span> bound below 0</td>', body)
    num = re.compile(r'<td>((?:<b>)?[−+\-]?\d[\d.,]*(?:\s*(?:→|GB|%|/55)\s*[−+\-]?[\d.,]*)*(?:</b>)?)</td>')
    body = num.sub(r'<td class="num">\1</td>', body)
    body = re.sub(r'<tr><td><b>', '<tr class="hl"><td><b>', body)

    # Persian summary
    body = re.sub(r'<div dir="rtl" style="[^"]*">', '<div class="fa" dir="rtl">', body)

    cover = f"""<section class="cover">
  <div class="brand"><span class="dot"></span>DCLab R&amp;D · Training Round 1 · Report 9</div>
  <h1>9 December: <em>the whole day</em> in one short report</h1>
  <p class="sub">The GLiNER table model, 07:45 → 22:10. Every test of the day with its number and verdict, each
explained in simple words, the scoreboard tonight, the lessons, the problems we fixed, the cost, and what runs next.</p>
  <div class="meta">{re.sub(r'class="card"', 'class="kpi"', re.sub(r'</?div class="cards">', '', cards))}</div>
  <div class="foot"><span>Scores: ROC-AUC, 55 selection tables, 50 labelled rows</span><span>No row of the 31 sealed test tables was read</span></div>
</section>"""
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Training Round 1 — Report 9: the whole day (9 December 2026)</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="{FONTS.replace('&', '&amp;')}" rel="stylesheet">
<style>
{(HERE / 'report_style_v3.css').read_text().replace('Training report 8', 'Training report 9')}</style>
</head><body>
{cover}
<section class="toc"><h2 class="keep">In this report</h2><ol>
{chr(10).join(toc)}
</ol>
<p class="endnote">How every score is made: each table's rows 1–50 teach, rows 51–250 are scored; choices are made on the
23 dev tables and judged once on the 55 selection tables by the keep rule fixed before each run. Built by
<code>reports/training/build_report_09.py</code> from <code>report_09_body.html</code>.</p></section>
{body}
</body></html>
"""
    OUT.write_text(page)
    pdf = OUT.with_suffix(".pdf")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=15000",
                    f"--print-to-pdf={pdf}", OUT.as_uri()], check=False, capture_output=True)
    print("wrote", OUT.name, pdf.name, pdf.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
