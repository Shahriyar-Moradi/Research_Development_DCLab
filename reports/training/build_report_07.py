"""Build Training Round 1, report 7: the DCLab GLiNER table model explained for a pitch, with examples.

    python3 reports/training/build_report_07.py [--pdf]

The numbers were read on 2026-12-07 from the stage 2b runs on the 55 selection tables at 50 labelled rows
(`exp.scores("BC3")`, `random_forest@k50`, `tabpfn@k50`; traits from `stage2/TRAITS.csv`). Example rows are pool rows
of public tables as the model reads them; the tweet is invented in the shape of the table's rows. No test row is read.
"""
from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "2026-12-07_round1_report_07.html"
E = html.escape


def bars(ours: float, forest: float, pfn: float) -> str:
    def one(name: str, v: float, cls: str) -> str:
        return (f'<div class="b"><span class="nm">{name}</span><span class="tr"><i class="{cls}" style="width:{v * 100:.1f}%"></i></span>'
                f'<span class="vl">{v:.2f}</span></div>')
    return ('<div class="bars">' + one("Our model", ours, "o") + one("Random forest", forest, "f") + one("TabPFN", pfn, "p")
            + '<div class="ax"><span></span><span class="tr"><b style="left:50%">0.5 = guessing</b><b style="left:100%" class="r">1.0 = perfect</b></span><span></span></div></div>')


def example(n: str, title: str, verdict: str, cls: str, question: str, cols: str, row: str, scores: tuple[float, float, float],
            what: str, why: str, careful: str) -> str:
    return f'''
<div class="exm">
<h3><span class="exn">{n}</span>{E(title)} <span class="tag {cls}">{verdict}</span></h3>
<div class="step">
  <div class="l">The question</div><div>{question}</div>
  <div class="l">The columns</div><div>{cols}</div>
  <div class="l">One row, as the model reads it</div><div><code class="row">{E(row)}</code></div>
</div>
{bars(*scores)}
<p><strong>What happened.</strong> {what}</p>
<p><strong>Why, as we read it.</strong> {why}</p>
<p class="small"><strong>Be careful.</strong> {careful}</p>
</div>'''


WINS = [
    example("1", "Tweets: pro-choice or pro-life?", "big win", "ok",
            "Is this tweet from the pro-life side or the pro-choice side?",
            "10 columns: the tweet's text, the author's name, the date, the number of likes and retweets, and some id numbers.",
            "author name: (a name); created at: 2022-06-27; text: (the tweet, often with a tag like #ProLife); retweet count: 0 (high); like count: 2 (very high)",
            (0.901, 0.459, 0.502),
            "Our model ranked the tweets correctly about 90 % of the time. The random forest and TabPFN scored 0.46 and 0.50. "
            "That is the same as flipping a coin.",
            "The answer is inside the words of the tweet. A random forest cannot read a sentence. To a forest, every tweet is just "
            "a different unknown code, so it has nothing to learn from. Our model reads the sentence, the way a person would.",
            "This is an easy case for any model that reads text: many tweets carry a tag that gives the side away. "
            "It proves that the usual table tools are blind to text. It does not prove that our model is very clever."),
    example("2", "Internet provider: will the customer leave?", "win over the forest", "ok",
            "Will this customer cancel the internet service (churn)?",
            "9 columns, all numbers: TV subscriber (1/0), movie package (1/0), subscription age, average bill, remaining contract, "
            "service failure count, average download, average upload, downloads over the limit.",
            "is tv subscriber: 1; is movie package subscriber: 1; subscription age: 6.07 (very high); bill avg: 21 (high); reamining contract: 0.15 (low); service failure count: 0 (high); download avg: 27 (middle)",
            (0.932, 0.734, 0.940),
            "Our model scored 0.93. The random forest scored 0.73. TabPFN scored 0.94, about the same as ours.",
            "Every value here is a number, but the <em>column names are plain words</em>: \"remaining contract\", \"service "
            "failure count\". A language model already knows that a short remaining contract and many failures go with leaving. "
            "The forest has to discover this from only 50 examples.",
            "A correction to an earlier summary: this table has no word columns, only word <em>names</em>. And TabPFN did just as "
            "well without reading any names, so the names are a likely reason, not a proven one."),
    example("3", "Customer churn with contract types", "small win", "ok",
            "Will this customer leave?",
            "9 columns: tenure, monthly charges, total charges, contract (Month-to-month, One year, ...), payment method, "
            "internet service (Fiber, DSL, ...), tech support (Yes/No), online security (Yes/No), support calls.",
            "tenure: 17 (low); monthly charges: 37.3 (very low); contract: Month-to-month; payment method: Debit; internet service: Fiber; tech support: Yes; online security: No; support calls: 2 (very high)",
            (0.593, 0.541, 0.519),
            "All three models are weak here: this table is hard. Ours is the best of the three, 0.59 against 0.54 and 0.52.",
            "Half the columns are words with a meaning: \"Month-to-month\", \"Fiber\", \"tech support: No\". Our model reads "
            "them as words. This is the typical business table we aim at.",
            "0.59 is still a weak score. On this table no model is good enough to act on with only 50 examples."),
    example("4", "Flights: will it be delayed?", "small win", "ok",
            "Will this flight be delayed?",
            "7 columns: airline (a code like 9E), flight number, airport from, airport to, day of the week, departure time, length.",
            "Airline: 9E; Flight: 3828; AirportFrom: SYR; AirportTo: DTW; DayOfWeek: 7; Time: 760 (middle); Length: 99 (low)",
            (0.619, 0.574, 0.491),
            "Ours 0.62, random forest 0.57, TabPFN 0.49 (no better than guessing).",
            "Most columns are codes with many different values (hundreds of airports and flights). With 50 rows, a forest almost "
            "never sees the same airport twice. Our model reads each code as text and can still use it a little.",
            "The gain is small and the table is hard for everyone."),
    example("5", "Stroke: is this patient at risk?", "small win", "ok",
            "Did this patient have a stroke?",
            "9 columns: age, gender, social and economic status (Low, Medium, High), hypertension, heart disease, body mass index, "
            "average glucose, diabetes, smoking status (Never, Former, Current).",
            "Age: 80.9 (very high); Gender: Male; SES: Low; Hypertension: 1; Heart Disease: 1; BMI: 29.2 (middle); Avg Glucose: 115 (high); Diabetes: 1; Smoking Status: Never",
            (0.809, 0.789, 0.754),
            "Ours 0.81, random forest 0.79, TabPFN 0.75.",
            "The column names and values are everyday medical words. A language model already \"knows\" that very high age, "
            "hypertension and heart disease go with stroke, before it sees a single labelled row.",
            "The lead over the forest is small (0.02). On one table, a gap this size can be luck."),
    example("6", "Mine safety: a dangerous seismic bump?", "win", "ok",
            "Will a high-energy seismic bump happen in the next shift? (a rare event: about 1 row in 8)",
            "15 columns: two hazard grades (a, b, c), the shift type, energy and pulse readings, and counts of earlier bumps.",
            "seismic: b; seismoacoustic: b; shift: W; genergy: 68690 (very high); gpuls: 1038 (very high); gdenergy: 37 (high); ghazard: b; nbumps: 0 (middle)",
            (0.853, 0.726, 0.702),
            "Ours 0.85, random forest 0.73, TabPFN 0.70.",
            "A mix of grades and numbers, where no single column gives the answer. The band words (\"very high\" energy, "
            "\"very high\" pulses) seem to be enough here.",
            "We cannot fully explain this win. The column names are short codes, not plain words."),
    example("7", "Blood donors: will they donate again?", "win over the forest", "ok",
            "Did this person donate blood in March 2007?",
            "4 columns, all numbers: months since last donation, number of donations, total blood donated, months since first donation.",
            "MonthsSinceLastDonation: 11 (high); NumberOfDonations: 11 (very high); TotalBloodDonated: 2750 (very high); MonthsSinceFirstDonation: 42 (high)",
            (0.762, 0.662, 0.772),
            "Ours 0.76, random forest 0.66, TabPFN 0.77 (a little above ours).",
            "Only 4 columns, and their names say exactly what they mean. \"Many donations, donated recently\" is what a person "
            "would also look at.",
            "TabPFN is as good here. We beat the forest, not the best model."),
    example("8", "A pure logic puzzle (\"three of nine\")", "win", "ok",
            "A made-up rule over 9 yes/no columns decides the answer.",
            "9 columns named F1 to F9, each 0 or 1. The names mean nothing.",
            "F1: 0; F2: 1; F3: 0; F4: 0; F5: 1; F6: 0; F7: 1; F8: 1; F9: 1",
            (0.974, 0.900, 0.870),
            "Ours 0.97, random forest 0.90, TabPFN 0.87.",
            "We do not know. There are no words to read here. It shows the model can also learn a pattern of 0s and 1s from 50 "
            "rows, at least sometimes.",
            "We include it to be honest: not every win comes from reading words."),
]

LOSSES = [
    example("9", "Letters from pixel measurements", "big loss", "bad",
            "Which group of letters is this? (from 16 measurements of a scanned letter)",
            "16 columns, all numbers, with names like x-box, x2bar, xy2br, yedgevx.",
            "x box: 4 (high); y box: 7 (middle); width: 6 (high); height: 5 (middle); onpixels: 4 (high); x bar: 10 (very high); x2bar: 3 (low); xy2br: 6 (middle)",
            (0.477, 0.839, 0.866),
            "Ours 0.48: worse than guessing. Random forest 0.84, TabPFN 0.87.",
            "The answer depends on exact numbers and how they combine (\"x-bar above 9 and y2bar below 4\"). Our model sees each "
            "number mostly as a rough word like \"high\". And names like \"xy2br\" tell a language model nothing.",
            "This is our worst table. It shows where the model should not be used alone."),
    example("10", "Speakers from sound measurements (Japanese vowels)", "big loss", "bad",
            "Is this sound from one given speaker?",
            "14 columns, all numbers: 12 sound coefficients, an utterance number and a frame number.",
            "utterance: 5 (very low); frame: 11 (high); coefficient1: 0.149 (very low); coefficient2: -0.398 (high); coefficient3: -0.0864 (very low); coefficient4: -0.301 (middle)",
            (0.697, 0.935, 0.962),
            "Ours 0.70, random forest 0.94, TabPFN 0.96.",
            "Again a table of pure measurements. \"coefficient7\" is not a word with a meaning, and small differences in the "
            "numbers decide the answer.",
            "Sensor and signal tables are the wrong place for our model."),
    example("11", "Credit: will the borrower be in serious trouble?", "loss", "bad",
            "Will this person be 90 days late on a debt within two years? (rare: about 1 row in 12)",
            "10 columns, all numbers: use of credit lines, age, times 30 to 59 days late, debt ratio, monthly income, open credit "
            "lines, times 90 days late, real-estate loans, times 60 to 89 days late, dependents.",
            "RevolvingUtilizationOfUnsecuredLines: 0.25 (middle); age: 47 (low); DebtRatio: 0.762 (high); MonthlyIncome: 4000 (low); NumberOfTimes90DaysLate: 0 (high)",
            (0.551, 0.678, 0.707),
            "Ours 0.55, random forest 0.68, TabPFN 0.71.",
            "Two things hurt us. The \"yes\" answer is rare, so 50 labelled rows hold only about 4 of them. And the key columns "
            "are counts where the exact value matters (0 times late or 1 time late), which our band words blur: here \"0\" is "
            "even shown as \"high\", because most rows are 0.",
            "Rare answers are a weak spot: on the 16 tables where \"yes\" is under 25 % of rows, we are 0.054 behind the forest."),
    example("12", "Loans with word columns, and we still lose", "loss", "bad",
            "Will this loan default? (about 1 row in 6)",
            "11 columns: age, income, home ownership (RENT, OWN, MORTGAGE), years employed, loan purpose (EDUCATION, MEDICAL, ...), "
            "loan grade (A to G), amount, interest rate, loan as a share of income, earlier default (Y/N), credit history length.",
            "person age: 23 (low); person income: 36000 (low); person home ownership: RENT; loan intent: EDUCATION; loan grade: A; loan amnt: 8000 (middle); loan int rate: 7.51 (low); loan percent income: 0.22 (high)",
            (0.727, 0.840, 0.808),
            "Ours 0.73, random forest 0.84, TabPFN 0.81.",
            "This table has word columns, yet we lose. A few columns decide almost everything (the loan grade, and the loan as a "
            "share of income). A forest finds one strong column fast. Our model spreads its attention over the whole sentence.",
            "Important for the pitch: words in a table do not guarantee a win. When one or two columns decide the answer, "
            "trees are better."),
]

TABLE20 = [
    ("Tweets: pro-choice or pro-life", "has text", 0.901, 0.459, 0.502),
    ("Internet provider churn", "numbers, plain names", 0.932, 0.734, 0.940),
    ("Electrical grid stability", "numbers", 0.852, 0.716, 0.691),
    ("Seismic bumps (mine safety)", "mixed", 0.853, 0.726, 0.702),
    ("Blood donors", "numbers, plain names", 0.762, 0.662, 0.772),
    ("Three of nine (logic puzzle)", "0/1 columns", 0.974, 0.900, 0.870),
    ("Solar flares", "numbers", 0.662, 0.607, 0.615),
    ("Customer churn with contract types", "mixed, words", 0.593, 0.541, 0.519),
    ("Flight delays", "codes, words", 0.619, 0.574, 0.491),
    ("Stroke risk", "mixed, words", 0.809, 0.789, 0.754),
    ("Home credit risk (HELOC)", "numbers", 0.733, 0.721, 0.740),
    ("Aircraft elevator control", "numbers", 0.952, 0.941, 0.947),
    ("Titanic survival", "numbers", 0.618, 0.632, 0.609),
    ("Small-business loans", "mixed, has text", 1.000, 1.000, 1.000),
    ("Marketing response", "numbers", 0.700, 0.742, 0.736),
    ("Home equity loans", "mixed", 0.725, 0.791, 0.774),
    ("Loans with word columns", "mixed, words", 0.727, 0.840, 0.808),
    ("Credit: serious trouble", "numbers, rare yes", 0.551, 0.678, 0.707),
    ("Japanese vowels (sound)", "numbers", 0.697, 0.935, 0.962),
    ("Letters from pixels", "numbers", 0.477, 0.839, 0.866),
]


def table20() -> str:
    rows = []
    for name, kind, g, f, p in TABLE20:
        best = max(g, f, p)
        diff = g - f
        tag = ('<span class="tag ok">win</span>' if diff > 0.015 else '<span class="tag bad">loss</span>' if diff < -0.015
               else '<span class="tag warn">about equal</span>')
        cell = lambda v: f'<td class="num">{"<strong>" if v == best else ""}{v:.3f}{"</strong>" if v == best else ""}</td>'  # noqa: E731
        rows.append(f"<tr><td>{E(name)}</td><td>{E(kind)}</td>{cell(g)}{cell(f)}{cell(p)}<td>{tag}</td></tr>")
    return ('<table><thead><tr><th>Table</th><th>Kind</th><th class="num">Our model</th><th class="num">Random forest</th>'
            '<th class="num">TabPFN</th><th>Against the forest</th></tr></thead><tbody>' + "\n".join(rows) + "</tbody></table>")


PAGE = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Training Round 1 · Report 7: the DCLab GLiNER table model, explained with examples</title>
<meta name="report-foot" content="selection tables only; the 31 sealed test tables are not read">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style></style>
</head><body>
<main>

<h1>A model that reads a table the way a person does</h1>
<p class="sub">The DCLab GLiNER table model, explained in simple words for a pitch: the idea, how it works, where it wins,
where it loses, and 12 real examples. 7 December 2026.</p>

<style>
  .bars {{ margin:10px 0 14px; }}
  .bars .b, .bars .ax {{ display:grid; grid-template-columns:120px 1fr 44px; gap:10px; align-items:center; margin:5px 0; font-size:13.5px; }}
  .bars .tr {{ position:relative; height:14px; background:var(--card); border:1px solid var(--line); border-radius:4px; }}
  .bars .tr::after {{ content:""; position:absolute; left:50%; top:-3px; bottom:-3px; border-left:1.5px dashed var(--faint); }}
  .bars i {{ display:block; height:100%; border-radius:3px; }}
  .bars i.o {{ background:#3355ff; }} .bars i.f {{ background:#8a93a6; }} .bars i.p {{ background:#0f9d8a; }}
  .bars .vl {{ font-weight:700; font-variant-numeric:tabular-nums; }}
  .bars .ax .tr {{ background:none; border:0; height:14px; }} .bars .ax .tr::after {{ display:none; }}
  .bars .ax b {{ position:absolute; top:0; transform:translateX(-50%); font-size:11px; font-weight:500; color:var(--soft); white-space:nowrap; }}
  .bars .ax b.r {{ transform:translateX(-100%); }}
  .exm {{ border:1px solid var(--line); border-radius:14px; padding:6px 20px 10px; margin:18px 0; }}
  .exm .step, .exm .bars, .exm p {{ break-inside:avoid; }}
  .exm h3 {{ break-after:avoid; }}
  .exm h3 {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
  .exn {{ display:inline-grid; place-items:center; width:28px; height:28px; border-radius:50%; background:var(--accentbg); color:var(--accent); font-size:14px; font-weight:750; }}
  code.row {{ display:block; white-space:normal; line-height:1.6; padding:6px 10px; }}
  * {{ -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
</style>

<div class="cards">
  <div class="card"><div class="k">Labelled rows it needs</div><div class="v">10 to 200</div><div class="n">it learns a new table in about 2 minutes</div></div>
  <div class="card"><div class="k">On a table of tweets</div><div class="v">0.90</div><div class="n">random forest 0.46, TabPFN 0.50</div></div>
  <div class="card"><div class="k">Average, all test tables</div><div class="v">0.740</div><div class="n">random forest 0.757, TabPFN 0.769</div></div>
  <div class="card"><div class="k">Mixed with TabPFN</div><div class="v">0.774</div><div class="n">better than each one alone</div></div>
</div>

<h2>1. The idea in one minute</h2>
<p>Companies keep their knowledge in tables: customers, orders, loans, support tickets. They want an answer for every row:
<em>will this customer leave? will this loan fail?</em></p>
<p>The usual tools for this are <strong>tree models</strong> (a random forest is the best known). A tree model is good with
numbers. But it <strong>cannot read words</strong>. To a tree, "Month-to-month contract" is just code number 3.</p>
<p>Our idea: <strong>write each row as a short sentence, and give it to a language model</strong>. A language model already
knows what "Month-to-month", "premium" or "asked how to cancel" mean. So it needs fewer examples to understand a new table.</p>
<div class="box ex"><strong>A real-life picture.</strong> A new employee joins a bank. They have never seen this bank's
customers. But they know what "unemployed", "student" and "late payment" mean. Show them 50 old loans with the outcome, and
they can make sensible guesses on the next ones. A tree model is like a calculator that has never heard a word: it must
learn the meaning of every code from zero.</div>

<h2>2. The problem we solve</h2>
<ul>
  <li><strong>Few examples.</strong> A "labelled row" is an old row where the answer is already known (this customer left;
  this one stayed). A new product, a new market or a new team often has only 10 to 200 of them.</li>
  <li><strong>Words in the table.</strong> Business tables are full of words: plan names, job titles, contract types, a
  reason for calling, a free note. Tree models throw most of that meaning away.</li>
</ul>
<div class="box ex"><strong>Example.</strong> A company launched a new subscription 2 months ago. Only 60 customers have
reached their renewal date, so only 60 rows have an answer. The team wants to know which of the other 3,000 customers
will leave. 60 rows is too few for most tools. It is the case our model is built for.</div>

<h2>3. How it works, in three steps</h2>
<div class="step">
  <div class="l">Step 1: a row becomes a sentence</div><div>Every column is written as "name: value".<br>
  <code class="row">tenure: 17 (low); monthly charges: 37.3 (very low); contract: Month-to-month; internet service: Fiber; tech support: Yes; support calls: 2 (very high)</code>
  Next to each number we add a word for its size: very low, low, middle, high, very high. The word says where the number
  sits among the other rows of the same table. "17" alone means nothing; "17 (low)" tells the model this customer is new.</div>
  <div class="l">Step 2: we trained it on many tables (done once, by us)</div><div>We took an open language model for
  classifying text (GLiNER2.5-Decide, 435 million parameters) and trained it further on <strong>98,898 rows from 622
  public tables</strong>. This taught it how to read table rows in general. This is the model we published.</div>
  <div class="l">Step 3: it learns your table (2 minutes, every time)</div><div>You give it the answers for a few rows of
  your own table, for example 50. It trains a small add-on (called a LoRA: a few million extra weights; the main model is
  not changed). Then it answers for all the other rows, with a number between 0 and 1 for each.</div>
</div>
<div class="box"><strong>What the answer looks like.</strong> For each row the model gives a score such as 0.91. A higher
score means "more likely yes". Use the scores to <em>rank</em> the rows (call the top 100 customers first). Do not read
0.91 as "a 91 % chance": the scores are good for ordering, not exact chances.</div>

<h2>4. How we measure it</h2>
<p>We tested on public tables the model <strong>never saw</strong> in training. For each table:</p>
<ol>
  <li>The model learns from <strong>50 labelled rows</strong>.</li>
  <li>It gives a score to up to <strong>200 other rows</strong>.</li>
  <li>We compare with the true answers, and compute one number: <strong>ROC-AUC</strong>.</li>
</ol>
<div class="box ex"><strong>ROC-AUC in plain words.</strong> Take one customer who really left and one who really stayed.
Did the model give the higher score to the one who left? ROC-AUC is how often it gets this right.
<strong>1.0</strong> = always right. <strong>0.5</strong> = right half the time, like flipping a coin.
<strong>0.9</strong> = right 9 times out of 10.</div>
<p>We compare with two other models, each learning from the <em>same</em> 50 rows:</p>
<ul>
  <li><strong>Random forest</strong>: the standard tree model that most data teams use.</li>
  <li><strong>TabPFN</strong>: the best published model today for small tables. It is also a neural network, but it reads
  only the numbers, not the words.</li>
</ul>

<h2>5. The honest overall result</h2>
<table><thead><tr><th>Model</th><th class="num">Average score</th><th>What it means</th></tr></thead><tbody>
<tr><td>TabPFN</td><td class="num"><strong>0.769</strong></td><td>the best on average</td></tr>
<tr><td>Random forest</td><td class="num">0.757</td><td>the standard</td></tr>
<tr><td><strong>Our model</strong></td><td class="num">0.740</td><td>close, but still behind on average</td></tr>
<tr><td><strong>Our model mixed with TabPFN</strong></td><td class="num"><strong>0.774</strong></td><td>better than each one alone (section 9)</td></tr>
</tbody></table>
<p>Table by table, our model beats the random forest on about <strong>1 table in 3</strong>, and beats TabPFN on a bit
fewer. So it does not win everywhere. It wins on <strong>certain kinds of tables</strong>. The next sections show which.</p>

<h2>6. Where it wins and where it loses</h2>
<table><thead><tr><th>Kind of table</th><th class="num">Against the random forest</th><th>In short</th></tr></thead><tbody>
<tr><td>Has a column of free text (a tweet, a note)</td><td class="num"><strong>+0.153</strong></td><td><span class="tag ok">wins</span> but only 3 tables, and one of them makes almost all of it</td></tr>
<tr><td>Hard tables with many word columns</td><td class="num"><strong>+0.032</strong></td><td><span class="tag ok">wins</span> on 6 of 11</td></tr>
<tr><td>No single column gives the answer</td><td class="num"><strong>+0.017</strong></td><td><span class="tag ok">wins</span> on 9 of 19</td></tr>
<tr><td>Hard tables (the forest scores under 0.75)</td><td class="num">+0.010</td><td><span class="tag warn">about equal</span></td></tr>
<tr><td>Mostly number columns</td><td class="num">−0.028</td><td><span class="tag bad">loses</span></td></tr>
<tr><td>One column decides most of the answer</td><td class="num">−0.035</td><td><span class="tag bad">loses</span></td></tr>
<tr><td>Easy tables (the forest scores 0.75 or more)</td><td class="num">−0.045</td><td><span class="tag bad">loses</span></td></tr>
<tr><td>The "yes" answer is rare (under 1 row in 4)</td><td class="num">−0.054</td><td><span class="tag bad">loses</span></td></tr>
</tbody></table>
<div class="box"><strong>The rule of thumb.</strong> When the meaning is in the <em>words</em> (text, category names, plain
column names) and many columns each help a little, our model does well. When the meaning is in <em>exact numbers</em> and
one or two columns decide, tree models do better.</div>

<h2>7. Eight examples where it wins, one by one</h2>
<p>Each example shows the question, the columns, one row the way the model reads it, and the three scores. The dashed
line marks 0.5, which is pure guessing.</p>
{"".join(WINS)}

<h2>8. Four examples where it loses, one by one</h2>
<p>A pitch is stronger when you know your weak spots before the audience finds them.</p>
{"".join(LOSSES)}

<h2>9. The strongest story: use both together</h2>
<p>Our model and TabPFN make <em>different</em> mistakes. One reads words; the other is sharp with numbers. So we mixed
their rankings: 80 % TabPFN, 20 % our model.</p>
<table><thead><tr><th>Model</th><th class="num">Average score</th></tr></thead><tbody>
<tr><td>Random forest</td><td class="num">0.757</td></tr>
<tr><td>TabPFN alone</td><td class="num">0.769</td></tr>
<tr><td><strong>TabPFN + our model</strong></td><td class="num"><strong>0.774</strong></td></tr>
</tbody></table>
<p>The gain is small on average (+0.005 over TabPFN), but it is steady: the mix was better on 31 of 55 tables. And on
tables with word columns the gain was larger (+0.012), on tables with free text larger again (+0.024).</p>
<div class="box ex"><strong>In a picture.</strong> Think of two analysts. One is excellent with a calculator but cannot
read. The other reads every note but is rough with numbers. Ask both, and trust the calculator more. You get a better
answer than from either one alone.</div>
<p class="small">This mix used an earlier setting of our model (average 0.724). The mix weight was chosen on the same
tables, so the true gain may be a little smaller.</p>

<h2>10. Twenty tables, side by side</h2>
<p>A sample of 20 of the test tables: 10 wins, 4 about equal, 6 losses. The best score in each row is bold.</p>
{table20()}

<h2>11. What to say in the pitch, and what not to say</h2>
<div class="box"><strong>Say this.</strong>
<ul>
  <li>"Most business tables are full of words. The standard tools cannot read them. Our model can."</li>
  <li>"It learns a new table from as few as 50 examples, in about 2 minutes."</li>
  <li>"On a table of tweets it scored 0.90, where the standard tools were at 0.5, a coin flip."</li>
  <li>"On tables rich in words it is ahead of a random forest. On pure-number tables the classic models still win, so we
  combine both, and the combination beats each one alone."</li>
  <li>"The model is public on Hugging Face under an open licence, with a free demo: anyone can upload a table and try it."</li>
</ul></div>
<div class="box bad"><strong>Do not say this.</strong>
<ul>
  <li>"We beat random forest" or "we beat TabPFN". On average we do not, yet (0.740 against 0.757 and 0.769).</li>
  <li>"It is proven." The tables above were also used to choose our settings, which flatters us a little. Some groups are
  very small (the text group is 3 tables).</li>
  <li>"It works on any table." It is weak on sensor data, on exact-number rules and on rare answers.</li>
</ul></div>
<div class="box warn"><strong>If an expert asks "is this a fair test?"</strong> Answer: "These are our working test tables.
We keep 31 more tables sealed. Nobody has looked at their scores. The final number will come from them, once."</div>

<h2>12. What comes next</h2>
<ul>
  <li><strong>A bigger training, running now.</strong> 650,000 rows from 805 tables (today's model: 98,898 rows from 622).
  Every table in it has a licence that allows commercial use. Result expected on 7 December 2026 in the evening.</li>
  <li><strong>Inside the DCLab product.</strong> A new section where a user uploads a table, picks the column to predict,
  and gets the predictions, with a random forest shown beside for comparison.</li>
  <li><strong>The sealed test.</strong> 31 tables, read once, for the final and fair number.</li>
  <li><strong>The vision.</strong> Tuned on a company's own tables, this becomes that company's own decision model, which
  grows with its data.</li>
</ul>

<h2>13. The words used here</h2>
<table><thead><tr><th>Word</th><th>Meaning</th></tr></thead><tbody>
<tr><td>Labelled row</td><td>A row where the answer is already known, used as an example to learn from.</td></tr>
<tr><td>Few-shot</td><td>Learning from only a few examples (here 10 to 200 rows).</td></tr>
<tr><td>Language model</td><td>A model trained on a lot of text, so it knows what words mean.</td></tr>
<tr><td>GLiNER</td><td>The open language model we started from. It is made to sort text into classes.</td></tr>
<tr><td>Random forest</td><td>Many small decision trees that vote. The standard tool for tables.</td></tr>
<tr><td>TabPFN</td><td>A neural network made for small tables of numbers. The best published one today.</td></tr>
<tr><td>ROC-AUC</td><td>How often the model gives a higher score to a "yes" row than to a "no" row. 1.0 is perfect, 0.5 is guessing.</td></tr>
<tr><td>LoRA</td><td>A small add-on trained on your rows. The main model stays as it is.</td></tr>
<tr><td>Churn</td><td>A customer leaving a service.</td></tr>
</tbody></table>

</main>
</body></html>
'''


def main(argv: list[str]) -> None:
    OUT.write_text(PAGE)
    print(f"wrote {OUT.name}")
    subprocess.run([sys.executable, str(HERE / "restyle.py"), str(OUT), *(["--pdf"] if "--pdf" in argv else [])], check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
