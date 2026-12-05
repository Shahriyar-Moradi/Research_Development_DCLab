# DCLab Go-To-Market Strategy, Pitches & 14-Day Plan (December 2026)

**Status:** Committed founder focus for the next 90–120 days (Dec 2026 – Mar 2027)  
**Companion Vision:** `docs/vision/VISION.md`  
**R&D Evidence Baseline:** `reports/training/TRAINING_LEDGER.md`, `evidence/campaigns/bakeoff_v1/`, `evidence/campaigns/pitfalls_v1/`  
**Sample Sales Deliverable:** `docs/vision/SAMPLE_5_DAY_AUDIT_REPORT.pdf` (source: `docs/vision/SAMPLE_5_DAY_AUDIT_REPORT.html`)

---

## 1. Locked Positioning (One Buyer, One Vertical, One Front Door)

Everything in this plan serves one non-negotiable 90–120 day goal: **close 1 to 3 paying pilot customers with measurable euro impact**, while building warm relationships in founder/ops communities and preparing clean traction for an accelerator or pre-seed round.

| Decision | Locked Choice |
|---|---|
| **Customer #1 (Buyer & User)** | **Founder, Head of Operations, or Head of Growth** at a **20–200 person E-commerce or Subscription Commerce company** with **0–1 data person**. |
| **Wedge Problem (Front Door)** | Preventable revenue loss hidden in order and customer tables: **(1) Customer Churn / Retention** (repeat buyers or subscribers about to stop) and **(2) Late Delivery / Return / Refund Risk** (orders likely to fail before dispatch). Lead every call with whichever hurts that company more. |
| **Core Differentiator** | **Private, leakage-safe, euro-verified ML.** Runs inside the customer's own environment (zero raw customer rows sent to external LLMs), automatically catches silent data leakage and ID/time traps, and proves savings on untouched holdout data before asking for budget. |
| **Delivery Model (Customers #1–#3)** | **Productized 4-week pilot** operated by the founder using local DCLab inside the customer's infra/machine. Every repeated onboarding step gets built into DCLab software so Customer #4+ runs as repeatable customer-operated software. |
| **Commercial Offer** | **Free 5-Day Private Data & ROI Audit** → converts to a **Paid 3-Week Pilot (€1,500–€3,000 flat)** *only* if Day 5 proves meaningful euro lift on untouched holdout data. |
| **R&D Guardrail (80/20 + Stop-Rule)** | **Mon–Thu (80%):** strictly customer outreach, discovery calls, community presence, and pilot execution using standard boosting / TabICL inside DCLab. **Max 1 day/week (20%):** GLiNER tested *only* on text-rich / few-shot tables, with a **hard stop on Dec 15, 2026** if it fails its pre-registered gate. |

---

## 2. Explicit Anti-Goals ("NOT Doing for 90 Days")

Protecting focus is harder than writing code. For the next 90 days, DCLab is **strictly NOT**:

1. **NOT "useful for any team"** (no pitching data scientists, marketing, sales, and finance all at once).
2. **NOT a coding IDE / "cheaper Claude Code or Cursor"** (business buyers want a weekly revenue-saving decision, never a notebook copilot).
3. **NOT selling ML techniques** (never pitch "multi-class classification, k-means, segmentation, anomaly detection, or foundation models" to a business buyer).
4. **NOT chasing real-time (<100ms) bank/fintech fraud** (high compliance/liability friction; defer until after Customer #3).
5. **NOT running unboxed model R&D** (no new model families, no general-table GLiNER tuning after Dec 15, no chasing +1% AUC while revenue is €0).

---

## 3. Pitches (Tested & Timed)

### 3.1 One-Sentence Hook (Communities, Networking & LinkedIn Bio)

> **"I help 20–200 person e-commerce and subscription companies catch churning customers and risky deliveries using their own private data — without hiring an ML team or sending customer tables to the cloud."**

---

### 3.2 The 1-Minute Pitch (~135 Words · ~55 Seconds Spoken)

> "Mid-size e-commerce and subscription companies — 20 to 200 people — lose 10 to 20% of revenue every year to two quiet leaks: repeat customers who silently stop buying, and orders that arrive late or get refunded.
>
> They already sit on the exact order and customer tables needed to catch this, but they can't afford a €200,000 data science team — and they can't upload private customer data to ChatGPT or an outside cloud.
>
> That's **DCLab**. We run privately inside their own environment — zero raw customer data leaves their servers — turn their raw tables into an honest, leakage-checked prediction model in days, and give their ops or growth team a weekly action list ranked by euro impact.
>
> We start with a free 5-day private audit: if we can't prove real savings on their own historical data, they pay nothing. If we do, they run a 3-week paid pilot."

---

### 3.3 The 2-Minute Pitch (~285 Words · ~110 Seconds Spoken)

*Use this for warm intro calls, mentor reviews, accelerator interviews, and investor coffee chats.*

> **[0:00–0:25 · The Specific Pain]**  
> "Talk to the founder or head of operations at any 20-to-200-person e-commerce or subscription business, and two problems quietly bleed 10 to 20% of their revenue every month: **repeat customers who silently churn before anyone notices**, and **orders that arrive late, get cancelled, or trigger refunds**.
>
> **[0:25–0:50 · Why Existing Options Fail]**  
> These companies already have the raw order, shipping, and subscription tables sitting in their database. Why aren't they using machine learning to stop the leak? Three reasons: first, hiring a senior ML team costs €200,000+ a year. Second, they cannot paste private customer and transaction tables into ChatGPT or an external cloud SaaS because of GDPR and customer trust. Third, when teams try quick DIY scripts or generic AI tools, silent data traps — like ID leakage or leaking post-delivery columns — produce fake 95% accuracy that fails the week it goes live.
>
> **[0:50–1:25 · What DCLab Does Differently]**  
> **DCLab** turns their private tables into a trustworthy weekly decision system in days instead of six months. It runs **100% inside their own environment** — zero raw customer rows ever leave their servers or touch an external LLM. Our engine automatically catches data leakage and time-split traps, benchmarks proven tabular models on untouched future holdout data, and delivers one plain-English action list every week ranked by euro value at risk — for example, the exact 10% of subscribers driving over a third of next month's churn, or the high-risk orders to intervene on *before* dispatch.
>
> **[1:25–1:45 · Proof & Go-To-Market]**  
> Across our internal benchmarks — including 7,043 subscription accounts and 11,107 timestamped delivery orders — DCLab catches leakage traps that inflate naive models by 18 to 30 AUC points, and builds honest holdout models (`0.84` AUC on churn, `0.94` forward-in-time AUC on delivery risk) in under a minute on standard hardware.
>
> **[1:45–2:00 · The Wedge & Ask]**  
> To remove all buyer friction, we start with a **free 5-day private Data & ROI Audit** on their historical tables. If we can't prove clear euro savings on untouched holdout data, they walk away with a free data-quality report and pay zero. If the numbers are real, they convert into a fixed **€1,500–€3,000 3-week pilot** to put the weekly decision workflow live — and each pilot hardens DCLab into repeatable, customer-operated software."

---

## 4. Objection Handling Cheat Sheet

| Objection | Short, Direct Answer |
|---|---|
| **"Are you building Claude Code / Cursor for ML?"** | "No. Coding tools are for engineers writing code. DCLab is for 20–200 person commerce businesses with 0–1 data people: we run privately on their tables and deliver a verified weekly retention or delivery-risk action list measured in euros." |
| **"We can't send customer PII to OpenAI or your cloud."** | "You don't. DCLab runs inside your own machine or VPC. Zero raw customer rows or personal fields leave your environment or go to external LLMs — our automated guardrails enforce that by design." |
| **"Can't our analyst just ask ChatGPT or build a quick spreadsheet?"** | "A spreadsheet can't score thousands of orders/customers weekly, and quick notebooks routinely leak future columns or IDs — in our own tests, common notebook mistakes inflate scores by 18 to 30 points. DCLab audits leakage automatically and proves real lift on untouched future holdout data." |
| **"Are you a consulting agency or a software startup?"** | "A software startup using a productized pilot wedge — the same way Palantir and Scale started. For our first 3 customers, I operate our local DCLab engine with them so we hit zero privacy friction and capture every real-world edge case directly into the product. By customer #4, it's repeatable software." |
| **"Why not build your own foundation model first?"** | "Because customers pay for honest euro savings, not model novelty. Our own ledger (`reports/training/TRAINING_LEDGER.md`) proved standard boosting and leakage-safe verification already beat early custom models on general tables. We cap custom model research to max 1 day/week with strict pre-registered gates." |

---

## 5. How the Free 5-Day Private Audit Works (Sales Engine)

| Day | What Happens | Customer Time Required | Output |
|---|---|---|---|
| **Day 1** | 30-min scoping call + private local export (CSV or read-only DB query) on customer's machine/VPC. Zero external upload. | 30–45 min | Agreed target definition (churn window or late-delivery threshold) + euro unit economics (LTV / refund cost). |
| **Day 2** | DCLab runs automated data quality, schema, ID, and leakage audit. | 0 min | Leakage & data-trap inventory (dropped IDs, post-event columns, missing joins, time gaps). |
| **Day 3** | Leakage-safe training & honest forward-in-time / holdout validation using DCLab's benchmarked tabular models. | 0 min | Locked holdout score with 95% confidence intervals vs. current baseline. |
| **Day 4** | Euro impact translation: top-decile capture, risk-tier table, top drivers, and sample weekly action list. | 0 min | 5-page Private Audit Report (same format as `SAMPLE_5_DAY_AUDIT_REPORT.pdf`). |
| **Day 5** | 30-min executive review with Founder / Head of Ops. | 30 min | **Go / No-Go decision:** if holdout euro lift is clear → sign **Paid 3-Week Pilot (€1,500–€3,000 flat)** to automate the weekly action list & track live results. If not → customer keeps the audit free. |

---

## 6. Ready-to-Use Outreach Messages

### 6.1 Warm Re-Engagement — Divan Mentors (Send Day 1)

> Subject: Quick update on DCLab — narrowed to one vertical & privacy-first wedge
>
> Hi [Name],
>
> Thank you again for taking time after my second pitch at Divan. Your feedback hit home — we were way too broad.
>
> We narrowed DCLab to one clear buyer and one privacy wedge: helping **20–200 person e-commerce and subscription companies** catch **customer churn** and **late-delivery / return losses** — running **100% privately inside their own environment** (zero customer rows leave their server).
>
> To remove buyer risk, we're offering a **free 5-day private Data & ROI Audit** to our first 3 design partners (it only converts to a paid 3-week pilot if we prove real euro savings on their untouched historical holdout data). I attached a 5-page sample audit report so you can see exactly what a founder gets on Day 5.
>
> Would you know 1 or 2 e-commerce or subscription founders or heads of ops who might be open to a quick 15-minute chat?
>
> Best,  
> Shahriar

### 6.2 Former Coworkers & Friends Intro Ask (Send Day 1–2)

> Hey [Name] — quick favor! I've narrowed DCLab down to helping 20–200 person e-commerce and subscription companies stop silent revenue loss from **customer churn** and **late deliveries/returns**, running 100% privately on their own data (no cloud LLM uploads).
>
> I'm doing a **free 5-day private data & ROI audit** for 3 companies this month to build our first case studies (only paid after Day 5 if we prove real savings on holdout data). Do you know any founder, COO, or head of growth/ops at an e-commerce or subscription brand I could ask for 15 minutes of feedback? Happy to send a 2-line forwardable blurb.

### 6.3 Community Value Post (Post Day 3 in 2 E-commerce / Founder Communities)

> **Title:** 3 silent data traps that make churn & delivery forecasts lie (and how to spot them without uploading customer data)
>
> Most 20–200 person e-commerce and subscription teams already have enough order/customer history to flag at-risk subscribers or late deliveries before they happen — yet when people try quick dashboards or AI scripts, the predictions fall apart in week two.
>
> Across our benchmark audits on 7,000+ subscription accounts and 11,000+ delivery orders, three traps caused almost every false alarm:
> 1. **Post-event leakage:** columns filled *after* a cancellation or dispatch slip into the model and create fake 95%+ accuracy.
> 2. **ID memorization:** customer or order IDs accidentally encoded against outcomes (in our test, this inflated accuracy by +18 AUC points on real churn data).
> 3. **Random splits on time-ordered orders:** mixing next month's orders into training hides seasonal/carrier drift.
>
> If anyone here runs ops or retention for an e-commerce/subscription brand and wants to sanity-check your own order/customer export privately (runs locally on your data, zero rows sent to cloud AI), I'm doing 3 free 5-day audits this month — happy to share a 5-page anonymized sample report in the comments or DM.

---

## 7. R&D Discipline & Dec 15 GLiNER Stop-Rule

- **Schedule rule (starts immediately):**
  - **Monday–Thursday (80%):** Zero custom model training. 100% outreach, discovery calls, community engagement, and preparing/running the Free 5-Day Private Audit using DCLab's proven boosting/TabICL + leakage-safe pipeline.
  - **Friday only (max 20%):** Focused GLiNER experiment **strictly** on text-rich / few-shot tables (where semantic context has a plausible edge over GBDT, e.g., support notes, return reasons, product descriptions).
- **Hard Stop-Rule (Monday, Dec 15, 2026):**
  - Evaluate the pre-registered Stage 2b text-rich / few-shot gate **once**.
  - **If it fails to beat or match boosting/TabICL with positive CI:** record the result in `reports/training/TRAINING_LEDGER.md` and **park GLiNER completely** until after Customer #3 has paid.

---

## 8. Concrete 14-Day Execution Plan (Dec 6 – Dec 19, 2026)

### Week 1: Warm Pipeline, Proof Asset & First Conversations (Dec 6 – Dec 12)

- [ ] **Day 1 (Sun Dec 6):** Review & rehearse the 1-minute and 2-minute pitches aloud 5 times (time yourself with a stopwatch: under 60s and under 120s). Review `docs/vision/SAMPLE_5_DAY_AUDIT_REPORT.pdf` so every number is effortless to explain.
- [ ] **Day 2 (Mon Dec 7):** Send personalized follow-ups (with the sample audit PDF) to **all Divan mentors** who shared contacts + **5 former colleagues/friends**. Target: 8+ warm messages sent today.
- [ ] **Day 3 (Tue Dec 8):** Send 10 warm/second-degree LinkedIn messages to Founders / Heads of Ops at 20–200 person e-commerce & subscription brands. Log every contact, reply, and objection in a simple tracker sheet.
- [ ] **Day 4 (Wed Dec 9):** Join **2 active e-commerce / SaaS founder or ops communities** and publish the value post (Section 6.3). Respond thoughtfully to every comment/DM — listen first, never hard-sell.
- [ ] **Day 5 (Thu Dec 10):** Run your first 3–5 discovery calls (15 min each). Ask two diagnostic questions on every call: *(1) "Between repeat-buyer churn and late deliveries/returns, which one costs you more headaches right now?" (2) "What stops your team from predicting it weekly today?"* Offer the Free 5-Day Audit to qualified leads.
- [ ] **Day 6 (Fri Dec 11 — max 20% R&D slot):** Run the single focused GLiNER text-rich / few-shot check ahead of the Dec 15 stop-rule. Do not spill into Saturday/Monday.
- [ ] **Day 7 (Sat Dec 12):** 30-min weekly review: count calls booked, top objections heard, and refine one line of the pitch if needed.

### Week 2: Close Audit #1 & Enforce the Stop-Rule (Dec 13 – Dec 19)

- [ ] **Day 8 (Sun Dec 13):** Follow up gently with everyone who hasn't replied from Days 2–4 (one short 2-sentence nudge).
- [ ] **Day 9 (Mon Dec 14):** Complete discovery calls #5–#8. Walk interested founders through pages 1, 3, and 4 of `SAMPLE_5_DAY_AUDIT_REPORT.pdf` live on screen (2 minutes max).
- [ ] **Day 10 (Tue Dec 15 — GLiNER HARD GATE DAY):** Read the pre-registered GLiNER gate result **once**. Log the verdict in `reports/training/TRAINING_LEDGER.md`. If FAIL → **park GLiNER** until Customer #3 pays.
- [ ] **Day 11 (Wed Dec 16):** Complete discovery calls #9–#10. Confirm **at least 1 company** for a Free 5-Day Private Audit and schedule their Day 1 scoping + local data export session.
- [ ] **Day 12 (Thu Dec 17):** Prepare a clean one-command local audit checklist (`dclab_core` + `dclab_rnd`) so Audit #1 runs smoothly on the customer's CSV/DB export with zero data leaving their machine.
- [ ] **Day 13 (Fri Dec 18):** Kick off Audit #1 Day 1 (or send 10 more targeted outreach messages if Audit #1 is still in scheduling).
- [ ] **Day 14 (Sat Dec 19):** **14-Day Checkpoint Review:**
  - **Green:** ≥ 10 real buyer conversations completed AND ≥ 1 Free 5-Day Private Audit started or scheduled.
  - **Amber:** 5–9 conversations, 0 audits scheduled → tighten the offer hook or test a narrower sub-vertical (pure subscription SaaS vs. physical D2C e-commerce) based on call notes.
  - **Red:** < 5 conversations → stop all coding completely for 5 days and focus 100% on booking calls.
