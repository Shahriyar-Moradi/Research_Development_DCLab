# Pricing models and price points for done-for-you AI/analytics services to SMEs (20–200 staff), UAE/GCC first

Research date: 2026-12-08. Exchange rate used: 1 USD = 3.6725 AED. AED figures in brackets are my conversions.
Source strength: **[strong]** = consulting firm / survey with stated sample; **[medium]** = named practitioner, press, or salary aggregator with data; **[weak]** = vendor blog, marketplace, sales playbook, review site, or AI-generated summary. Several important numbers below come only from weak sources; they are flagged.

## 1. Which pricing models exist for AI services, how do they compare, and is there a shift to outcome-based pricing?

### Takeaway
Outcome-based pricing is real but still rare (about 5–10% of AI vendors in 2025–2026). It works where the outcome is observable, clearly caused by the AI, and easy to write into a contract (customer support is the clear case). Most of the market is moving to **hybrid** pricing: a fixed base (seat, fee, or committed capacity) plus a variable part. For a churn/sales-prediction service, the outcome ("customers saved", "extra sales") is hard to attribute to the model alone, so a fixed base with a small, capped performance bonus fits the evidence better than pure outcome pricing.

### Cited Findings
**Survey evidence on adoption (2025–2026)**
- Kyle Poyar's 2025 State of B2B Monetization survey (April–May 2025, 240+ software and AI companies, typical respondent US, $1–20M ARR): flat-fee subscriptions fell from 29% to 22%, seat-based fell from 21% to 15%, and **hybrid rose from 27% to 41%** over 12 months. He says outcome-based pricing is "still out of reach for 95% of the market." Full report is paywalled. **[medium]** — [Growth Unhinged, Jun 4 2025](https://kylepoyar.substack.com/p/2025-state-of-b2b-monetization)
- A secondary summary of the same survey says 5% use outcome-based pricing and 25% expect to adopt it by 2028. **[weak: secondary summary; the 25%-by-2028 figure was not visible in the free article]** — [Schematic summary](https://schematichq.com/monetizing-ai/kyle-poyar-the-state-of-ai-pricing-in-2025)
- Bain (Aug 10 2026; review of ~200 B2B SaaS pricing pages, June 2026): among companies adding an AI meter, about **55% are output-based, 35% effort-based (tokens, compute, agent hours), 10% outcome-based**. About one in five AI-native companies still rely mostly on per-seat licensing. "About four out of every five vendors introducing AI pricing are choosing capacity models" (commit to a fixed amount, no rollover). **[strong]** — [Bain, "AI pricing: a reality check on effort, usage and outcomes"](https://www.bain.com/insights/ai-pricing-a-reality-check-on-effort-usage-and-outcomes/)
- Bain: outcome pricing works when the outcome is **observable, uniquely attributable to the AI, and contractible**. Customer support meets this (Zendesk, Sierra, Fin, Decagon). **Marketing attribution, HR decisions and engineering productivity are harder to measure.** Bain expects outcome pricing to stay "compelling but relatively narrow in scope" for several years. Outcome deals are "complex and slow to negotiate, and difficult to bill at scale." — [Bain](https://www.bain.com/insights/ai-pricing-a-reality-check-on-effort-usage-and-outcomes/)
- Simon-Kucher white paper "Monetizing GenAI and AI Agents" (2026): pricing metrics of AI agents today are **seat-based 41%, fixed fee 30%, usage-based 23%, outcome-based 7%**. Outcome pricing is "often the most effective at attracting customers" (buyers see it as fair and low risk) but is "harder to implement, require[s] strong attribution, and demand[s] a higher level of customer trust." Customers "continue to seek predictability"; the emerging answer is hybrids: step models, commit levels, or credit packs. **[strong]** — [Simon-Kucher PDF](https://www.simon-kucher.com/sites/default/files/perspectives-files/2026_WP_Monetizing%20GenAI%20and%20AI%20Agents_Simon-Kucher.pdf)
- Simon-Kucher: 76% of AI buyers prefer usage-based pricing; **only 10% of buyers currently prefer outcome-based pricing**. Its Global Software Study 2025 (n=516): 76% of software firms launched AI features in the last 24 months, 96% plan to in the next 24; two-thirds hit their AI revenue/profit targets but most targets were only 0–10%. 45% plan to use two or more AI monetization models; planned AI monetization: premium plan bundling 42%, seat-based add-ons 41%, usage-based add-ons 39%, outcome-based add-ons 35%. — [Simon-Kucher PDF](https://www.simon-kucher.com/sites/default/files/perspectives-files/2026_WP_Monetizing%20GenAI%20and%20AI%20Agents_Simon-Kucher.pdf)
- Simon-Kucher's guidance by situation: "High autonomy, low attribution = base fee + credit model on activities"; "Low autonomy, low attribution, high sophistication = explore a higher fixed base, with a fair use policy." — [Simon-Kucher PDF](https://www.simon-kucher.com/sites/default/files/perspectives-files/2026_WP_Monetizing%20GenAI%20and%20AI%20Agents_Simon-Kucher.pdf)
- Simon-Kucher 2026 Global Software Study (as summarised in search results; full text not read): **66% of buyers demand measured financial return, 61% need CFO approval, 55% expect payback within 12 months** before approving AI spend. Its Business Services AI Study 2026 (n=182) suggests value-based pricing "has not gained meaningful traction" in business services; outcome pricing gains ground mainly where outputs are easy to define. **[medium: from search snippet, not verified in full report]** — [Simon-Kucher insight page](https://www.simon-kucher.com/en/insights/key-ai-monetization-tech-companies)
- Futurum (Oct 2025): 31% of enterprise buyers preferred outcome-based pricing for GenAI, behind consumption pricing at 38%. **[medium; enterprise sample, not SME]** — [Futurum press release](https://futurumgroup.com/press-release/enterprise-software-buyers-prefer-consumption-and-outcome-based-pricing/)

**Outcome-pricing examples**
- Intercom Fin: **$0.99 per outcome** [AED 3.64], $49/month minimum [AED 180] including 50 outcomes; Fin Voice $1.99 per voice outcome; an outcome is counted once per conversation; reopened conversations refunded. **[vendor page]** — [Fin pricing](https://fin.ai/en/pricing)
- Intercom first tried an "AI-confirmed resolution" definition; customers did not trust it, so it moved to "confirmed or assumed resolution." More than 17% of customers adopted outcome pricing; ~$1 per AI resolution vs ~$10 for a human resolution (~90% saving); Fin's share of resolved tickets rose from 15% in month one to 45% by month five. Intercom kept seat pricing alongside for human agents. — [Simon-Kucher case study in PDF](https://www.simon-kucher.com/sites/default/files/perspectives-files/2026_WP_Monetizing%20GenAI%20and%20AI%20Agents_Simon-Kucher.pdf); see also [Stripe customer story](https://stripe.com/customers/intercom-pricing)
- Fin reportedly launched at $1.90 per resolution and was cut to $0.99. **[weak: aggregator]** — [DEV Community](https://dev.to/omar_bni_f6856a8bb0e021e9/intercom-fin-pricing-in-2026-the-real-math-behind-099-62j)
- Zendesk: a competitor's guide claims Zendesk moved to per-verified-resolution billing in May 2026, ~$1.20–$1.50 per verified resolution on committed plans and ~$2.00 pay-as-you-go. **[weak: written by rival Intercom; not checked on Zendesk's page]** — [Intercom comparison guide](https://www.intercom.com/learning-center/ai-customer-service-agent-pricing-comparison)
- Sierra: no public price; custom enterprise contracts, paid when conversations are handled/resolved. **[weak: Sacra AI-generated summary]** — [Sacra](https://sacra.com/chat/h/92f14215-5b63-4c19-b163-e6464f7757b8/)

**Gain-sharing / risk-share in consulting**
- Gainshare = split verified benefits above a baseline; risk-share = part of the fee at risk for missed targets. Advice: define success before work starts, tie contingent fees to metrics the client's own executives are measured on, and use caps, tiers or collars. **[weak/medium: consultant framework site]** — [Umbrex](https://umbrex.com/resources/frameworks/pricing-frameworks/gainshare-risk-share-pricing/)
- Example: George Group took half its fees fixed and half tied to promised results. **[medium; old trade press]** — [IndustryWeek](https://www.industryweek.com/leadership/companies-executives/article/21951447/sharing-the-risk)
- KPMG UK consulting head: fully contingent pricing works in only a small number of cases. — [Consultancy.uk](https://www.consultancy.uk/news/1048/performance-based-pay-gaining-speed-in-consulting)
- Cons of performance fees: needs high trust and significant upfront investment by the provider; results hard to measure. — [CIO](https://cio.com/article/2397240/outsourcing-4-new-it-outsourcing-pricing-models-gain-popularity.html); fees at risk can push consultants toward short-term goals. — [Chief Executive](https://chiefexecutive.net/roi-based-consulting-contracts-pros-cons/amp)

### Inferences
- Comparison of models for DCLab (my synthesis of the sources above):
  - **Monthly retainer (fixed):** predictable cash for both sides; matches what buyers say they want (predictability). Risk: client asks "what am I paying for this month?" unless a monthly deliverable is visible. Best once value is shown.
  - **Fixed-price project:** cash up front, clear scope; no recurring revenue; scope creep risk on messy SME data.
  - **Pilot-then-retainer:** the common B2B AI path (see section 3); pilot cash covers cost of proof; conversion is the key risk.
  - **Per-outcome:** strongest sales hook, but Bain's three tests (observable, attributable, contractible) are weak for churn: a "saved customer" needs a control group to prove the model caused it. Cash arrives late and is lumpy; the provider carries the risk that the client never acts on the predictions.
  - **Per use case / per decision (e.g., per scored customer list):** an "output" meter in Bain's terms (55% of AI meters). Easy to bill; does not prove value.
  - **Value-based / gain-share:** highest upside, but needs a measured baseline and trust; small firms rarely have clean baselines.
  - **Hybrid base + capped bonus:** fits the majority trend (hybrid 27% → 41% in Poyar's survey; Simon-Kucher's "base fee" advice for low-attribution cases).
- Churn prediction for SMEs is "low attribution": the model only finds at-risk customers; the client's staff must act. So outcome pricing would make DCLab's revenue depend on the client's own sales team. This is a real risk to flag.
- A fair performance bonus can still work if it is measured with a **holdout group** (a random set of at-risk customers who get no retention action), which makes the outcome attributable. This also fits DCLab's research rules (one holdout, measured honestly).

### Gaps
- I did not find OpenView data for 2024–2026 (OpenView closed its SaaS benchmarks work in 2024; not verified this session).
- I did not find L.E.K. survey numbers on outcome pricing.
- No source gives outcome-pricing adoption specifically for **services firms selling to SMEs**, or for the GCC.
- Zendesk's own outcome-pricing page was not checked.

## 2. What do analytics / data-science / ML services cost (global and UAE), how do no-code tools compare, and what does a Dubai data scientist cost to hire?

### Takeaway
A done-for-you analytics or AI retainer for small firms is commonly quoted at about **$500–$4,500/month [AED 1,800–16,500]** by agencies (weak sources), while a fractional senior data scientist runs about **$9,800–$14,000/month [AED 36,000–51,400]**. Self-serve no-code prediction tools cost **$49–$1,999/month [AED 180–7,340]**. A Dubai data scientist's salary is roughly **AED 16,000–21,000/month [$4,400–5,800]** at mid-to-senior level (job-site data), before visa and other costs. These numbers set the floor (tools), the ceiling (fractional expert or hire), and the middle where DCLab's service would sit.

### Cited Findings
**Fractional / freelance data scientists (global, USD)**
- Go Fractional: fractional data scientist average about **$198/hr** [AED 727], middle half $175–250/hr [AED 643–918]; at ~14 hrs/week this is roughly **$9,800–14,000/month** [AED 35,990–51,415]. Senior data scientist average ~$221/hr. **[weak/medium: talent marketplace]** — [Go Fractional rates](https://www.gofractional.com/insights/rates/data-scientist)
- Upwork: $35–$250/hr for data scientists. **[weak: marketplace]** — [Upwork](https://www.upwork.com/hire/data-scientists/cost/)
- Fiverr (Jan 2026): $42–$75/hr; fixed projects $109–$500. **[weak: marketplace; low end]** — [Fiverr guide](https://www.fiverr.com/resources/guides/costs/data-scientist)
- Twine: senior $200–300/hr; day rates $500–900 mid-level, $800–1,600 senior. **[weak]** — [Twine](https://www.twine.net/blog/freelance-data-scientist-rates)

**AI / automation agency retainers (global, USD)**
- Small-business retainers ~$500/month; productized packages $1,800–$4,500/month; $20,000+ for mid-market/enterprise. **[weak: vendor blog]** — [DEV Community (jahanzaibai)](https://dev.to/jahanzaibai/what-do-ai-automation-services-actually-cost-the-2026-pricing-reality-595k)
- Other estimates: small business $1,000–$3,500/month for one or two workflows plus light maintenance; support-only retainers $500–$2,000/month; one-off builds $1,500–$12,000 [AED 5,500–44,100]. **[weak: vendor blogs]** — [Taskip](https://taskip.net/ai-automation-agency-pricing/); [Digital Agency Network](https://digitalagencynetwork.com/ai-automation-pricing/)

**UAE / Dubai analytics and BI consultants (AED)**
- Dubai/Abu Dhabi BI consultant hourly estimates: junior AED 220–350/hr [$60–95]; mid AED 365–550 [$99–150]; senior AED 590–920+ [$161–251]; excluding VAT and travel. Local Dubai agency rates AED 450–650/hr projected for 2026. **[weak: vendor blog, 2026 projections; the vendor's own pages disagree with each other]** — [Abbacus Technologies](https://www.abbacustechnologies.com/?p=19083)
- BI project tiers in UAE: basic reporting AED 25,000–75,000 [$6,800–20,400]; departmental integration and advanced analytics AED 75,000–250,000 [$20,400–68,100]; enterprise BI/warehouse AED 250,000+. **[weak: vendor blog]** — [Abbacus Technologies](https://www.abbacustechnologies.com/?p=19064)
- Clutch lists Dubai Power BI consultancies at $50–99/hr [AED 184–364] and some Dubai BI/big-data firms at $25–49/hr [AED 92–180]. **[medium: directory self-reported bands]** — [Clutch Dubai Power BI](https://clutch.co/ae/it-services/analytics/power-bi/dubai); [Clutch Dubai analytics](https://clutch.co/ae/it-services/analytics/dubai)

**No-code prediction tools (self-serve alternatives)**
- Pecan AI: Starter **$950/month** [AED 3,489], Team **$1,750/month** [AED 6,427], Enterprise custom. **[vendor page; review sites say sales contact needed]** — [Pecan pricing](https://pecan.ai/_pricing)
- Akkio: Starter $49 [AED 180], Professional $499 [AED 1,833], Business $1,499/month [AED 5,505]; G2 says Akkio has not provided pricing, so tiers may be outdated. **[weak: review site]** — [TrustRadius Akkio](https://www.trustradius.com/products/akkio/pricing)
- Obviously AI: Limited Access $300/month [AED 1,102] (1 user, 12,000 predictions); Full Access $999/month [AED 3,669]; Data Scientist plans $999–$1,999/month. **[weak: review site]** — [TrustRadius Obviously AI](https://www.trustradius.com/products/obviously-ai/pricing)

**Hiring a data scientist in Dubai / UAE**
- Naukrigulf: Dubai data scientist AED 6,666–25,000/month, **average AED 16,270** [$4,430] (only 12 salaries); senior data scientist Dubai average **AED 21,321/month** [$5,806]. **[medium: job site, small sample]** — [Naukrigulf DS Dubai](https://www.naukrigulf.com/salaries/data-scientist-salary-in-dubai); [Naukrigulf senior DS](https://www.naukrigulf.com/salaries/senior-data-scientist-salary-in-dubai)
- GulfTalent: UAE data scientist ~AED 10,000/month; Dubai pays highest among UAE cities. **[medium]** — [GulfTalent](https://gulftalent.com/symfony_web/index.php/mobile/uae/salaries/data-scientist)
- Payscale: data scientist with ML skills average base **AED 120,805/year** [$32,900; ~AED 10,070/month]; experienced ~AED 336,000/year. **[medium: self-reported]** — [Payscale](https://payscale.com/research/AE/Job=Data_Scientist/Salary/d56f3921/Dubai-Machine-Learning)
- The National (Sep 2025, Levels.fyi data): G42 data scientist median package ~**AED 473,000/year** [$128,800]; ML engineers ~AED 408,000; senior data scientists in the UAE AED 360,000–538,000/year [$98,000–146,500]. This is the top end (large AI employers). — [The National](https://www.thenationalnews.com/future/technology/2025/09/02/ai-salaries-in-uae-compete-with-us-but-a-skills-gap-remains)
- Michael Page 2027 guide (via Khaleej Times): agentic AI engineers up to AED 70,000/month. — [Khaleej Times](https://khaleejtimes.com/business/dh200000-monthly-uaes-top-jobs-in-ai-healthcare-for-2027-revealed); role table at [Michael Page UAE](https://www.michaelpage.ae/salary-guide/uae/ai-data-and-analytics/data-science-ai-data-scientist)
- Sources conflict a lot: Indeed shows a Dubai average of only AED 8,138/month; Leapscholar claims AED 42,500–53,500/month. **[both weak / unverified]** — [Indeed UAE](https://ae.indeed.com/career/data-scientist/salaries); [Leapscholar](https://leapscholar.com/questions/what-can-i-expect-to-earn-as-a-data-scientist-in-the-uae-in-2026)

### Inferences
- Price ladder a UAE SME will compare against (my synthesis):
  1. No-code tool: AED 180–7,300/month, but the SME must do the work itself (data prep, choosing targets, acting).
  2. Small-business AI agency retainer: AED 1,800–16,500/month (weak sources).
  3. Hire a mid-level data scientist in Dubai: ~AED 16,000–21,000/month salary alone, plus recruiting time, visa and benefits, plus the risk that one person cannot do data engineering, modelling and business action.
  4. Fractional senior data scientist (global marketplace rates): AED 36,000–51,000/month.
- So a DCLab monthly fee of roughly **AED 5,000–15,000 [$1,360–4,080]** would sit above self-serve tools, well below a hire, and inside agency retainer ranges. The strongest anchor in sales talks is "less than one junior hire" (AED 16k/month), not "cheaper than Pecan".
- Risk: firms with 20–50 staff may compare against Akkio/Obviously AI at a few hundred dollars and see AED 10k/month as expensive unless the service visibly includes the work (data cleaning, weekly at-risk lists, actions).

### Gaps
- No reliable published price for a **churn-model project** specifically (searches found only freelance gig listings without visible prices). — e.g., [Upwork churn model listing](https://www.upwork.com/services/product/development-it-a-customer-churn-prediction-model-for-retention-with-roi-calculator-1994354088952749458)
- No independent UAE survey of **analytics agency retainers** in AED; only vendor-blog estimates.
- Cooper Fitch and Hays 2025 UAE salary tables for data scientists were not accessible (gated PDFs).
- Fully-loaded employer cost in the UAE (visa, medical insurance, end-of-service gratuity, recruitment fee) was not sourced in this session.
- Clutch's average project size for UAE analytics firms was not extracted.

## 3. How should a pilot be priced and structured (paid vs free, credit toward contract, success criteria, conversion)?

### Takeaway
Common practice: a **paid** pilot, short and fixed-scope, with 2–3 written success criteria and a named judge, and the fee **credited toward the first-year contract** if the client converts. Claims that paid pilots convert much better than free ones (e.g., 40–60% vs under 10%) come only from vendor playbooks and could not be verified. General AI-pilot failure rates are high (often cited 70–95%), so the pilot's design matters more than its price.

### Cited Findings
- Example: an eight-week pilot at **$20,000 credited against a $120,000 annual contract** (≈17% of year-one value). **[weak: sales content]** — [Rework](https://resources.rework.com/libraries/ai-startup-growth/ai-pilots-to-contracts)
- Price the pilot as a share of the expected annual contract, credit it to year one on conversion; set 2–3 measurable criteria with a named person who judges them; write the conversion terms into the pilot agreement. **[weak: practitioner blog]** — [Pravin Kumar](https://www.pravinkumar.co/blog/how-to-price-a-paid-pilot-for-a-first-enterprise-deal-2026)
- Pear VC suggests discounting a pilot 20–50% vs list price to reduce friction. **[medium: VC firm blog]** — [Pear VC](https://pear.vc/?p=20414)
- Vendor example: pilot fees go toward the annual contract if the customer proceeds. **[weak: vendor page]** — [Ademero](https://www.ademero.com/ai-pilot-program)
- Conversion claims: 40–60% for paid pilots vs under 10% for free trials, attributed to Forrester but **not verified**. **[weak]** — [Autonomy AI sales playbook](https://autonomy-sales.pages.dev/deck-sales-process.html). 68% converted when pilots had clear criteria, timelines, payment and pre-agreed terms. **[weak]** — [Rework pilot programs](https://resources.rework.com/libraries/deal-closing/pilot-programs)
- Menlo Ventures 2025 (as cited by Rework): **47% of AI deals reach production vs 25% for traditional SaaS**. **[medium: secondary citation of a VC report; not read directly]** — [Rework](https://resources.rework.com/libraries/ai-startup-growth/ai-pilots-to-contracts)
- Zapier survey: 68% of organizations with $250k–$499k AI budgets say most or all pilots reach production. — [Zapier](https://zapier.com/blog/ai-pilot-survey/)
- MIT NANDA (mid-2025) widely cited: 95% of GenAI pilots show no measurable return; other studies put 70–88% of AI pilots never reaching production. **[secondary citations; enterprise GenAI, not SME predictive analytics]** — [Workato summary](https://www.workato.com/the-connector/ai-in-business-2025/); [CIO "AI pilot trap"](https://www.cio.com/article/4207238/beware-of-the-ai-pilot-trap.html)
- Qualitative vendor view: "Free pilots attract people who are curious, not people who are committed." **[weak]** — [DEV Community (devaland)](https://dev.to/devaland/what-a-paid-ai-pilot-looks-like-4fbn)

### Inferences
- For DCLab's plan (5-day audit → 3-week pilot → monthly fee):
  - A **free audit** is defensible as a sales cost if it is short and produces a written "data readiness + value estimate" document; it filters out firms with no usable data. A **paid** audit (small fee, credited later) is a stronger filter of commitment.
  - A **3-week pilot** is short for churn: churn often plays out over months, so the pilot cannot prove "churn went down." Success criteria must instead be things measurable in 3 weeks: model quality on a past time period (backtest on a later holdout period), a ranked at-risk list the client agrees is useful, and an agreed experiment plan (treatment vs holdout group) for the paid phase. Promising a churn reduction inside 3 weeks would be a mistake.
  - Pilot price heuristic from the sources: ~15–25% of expected year-one value, credited on conversion. E.g., if the monthly fee is AED 8,000 (AED 96,000/year), a pilot of AED 15,000–24,000 [$4,100–6,500] credited to the first months.

### Gaps
- No independent study comparing paid vs free pilot conversion rates.
- No pilot-to-paid conversion data for SMEs or for the GCC.
- Menlo Ventures report not read directly.

## 4. How to estimate the customer's value from churn prediction, the value-capture share, and real case studies

### Takeaway
Real case results usually show a **10–25% relative drop in churn** after a model plus retention actions (e.g., telecom 10–15% over 18 months; a SaaS case 4.5% → 2.9% monthly). The "price at 10–20% of value created" rule is widely repeated but **I found no published source for it**; it is a practitioner heuristic. For small firms, the money value can be small, which limits what DCLab can charge on value alone (worked example below).

### Cited Findings
**Retention economics**
- Reichheld (Bain) line of work: a 5-point retention gain moved profits 25% to 80% across more than two dozen service businesses (1990 Journal of Retail Banking paper); the often-quoted "25%–95%" figure is a later restatement. HBR "Zero Defections" (1990) examples: a 5% cut in defections gave 85% more profit at a bank branch system, 50% at an insurance brokerage, 30% at an auto-service chain. **[medium: old, widely misquoted]** — [Gale abstract](https://go.gale.com/ps/anonymous?id=GALE%7CA9295626); [OUP research insight](https://learninglink.oup.com/access/content/marketing-5e-student-resources/baines5e-chapter-15-2-research-insights); [CIO restatement](https://www.cio.com/article/270943/it-organization-customer-relations-how-to-build-customer-loyalty-in-an-internet-world.html)

**Case studies with numbers**
- McKinsey telecom: a carrier using analytics-driven retention campaigns **cut churn by 10–15% over 18 months**. **[strong-ish: consultant's own case]** — [McKinsey PDF](https://www.mckinsey.com/~/media/McKinsey/Industries/Technology%20Media%20and%20Telecommunications/Telecommunications/Our%20Insights/Reducing%20churn%20in%20telecom%20through%20advanced%20analytics/Reducing-churn-in-telecom-through-analytics.pdf)
- Simon-Kucher MyBase (B2B media company): churn rate decreased by more than 10%; margin increase over €10 million in the first year. **[medium: consultant's own case]** — [Simon-Kucher case](https://www.simon-kucher.com/en/insights/how-mybase-reduced-churn-b2b-media-company)
- Microsoft Dynamics 365 example (Proseware): churn fell from 6% to 4.5%; projected to retain $50M+ revenue per year. **[weak: illustrative vendor example; projection]** — [Microsoft blog](https://cloudblogs.microsoft.com/dynamics365/?p=111371)
- SaaS case: monthly churn from an average 4.5% to a stable 2.9%. **[weak: self-published]** — [DEV Community](https://dev.to/michaelaiglobal/deconstructing-a-35-churn-reduction-a-technical-case-study-for-saas-builders-59bh)
- dotData industrial supplier: claims $200M annual revenue saved; a different write-up says $40M. **[weak: vendor marketing; inconsistent numbers]** — [dotData](https://dotdata.com/resources/case-study/multinational-industrial-supplier-saves-200m-per-year-with-ai-based-customer-churn-prediction/)
- TTEC client story: customer churn "cut in half." **[weak: vendor]** — [TTEC](https://www.ttec.com/client-stories/customer-churn-cut-half-retention-strategy)

**Value capture**
- No source found for "capture 10–20% of value." Umbrex gives a case-by-case example (aim to capture "a portion — say $30,000–$50,000" while leaving the customer clearly better off), not a percentage. — [Umbrex](https://umbrex.com/?p=217128)
- Bain: every 1% improvement in realized price gives about an 8% increase in operating profit (argument for pricing well, not a capture share). — [Bain B2B pricing](https://www.bain.com/b2b-pricing)
- Simon-Kucher's Intercom example of value anchoring: "if one AI-resolved ticket saves $10 of human labor, can we charge $5? Or $9? Or only $1?" Intercom chose ~$1 against ~$10 (≈10% capture). — [Simon-Kucher PDF](https://www.simon-kucher.com/sites/default/files/perspectives-files/2026_WP_Monetizing%20GenAI%20and%20AI%20Agents_Simon-Kucher.pdf)

### Inferences
- **Worked value estimate (all inputs are assumptions, not sourced):** an SME with AED 20M yearly revenue, 20% of revenue lost to churn per year (AED 4M). A model plus actions cuts churn by 10% relative (low end of McKinsey's 10–15%) → AED 400,000 revenue kept. At 40% gross margin → **AED 160,000/year margin saved**. Capturing 10–20% → **AED 16,000–32,000/year ≈ AED 1,300–2,700/month**.
  - Meaning: for a 20–50-person firm, pure value-based pricing may justify **less** than DCLab's planned monthly fee. The fee must be justified also by other value (sales forecast, saved analyst time, one less hire) or DCLab should target firms with larger revenue at risk (e.g., subscription, B2B distribution, telecom resellers, gyms/clinics with recurring customers).
  - The Intercom anchor (~10% of the human cost) suggests buyers expect a large share of the value to stay with them.
- To make value provable, the paid service should run a **holdout group** (some at-risk customers get no action), so the saved revenue can be measured instead of claimed.

### Gaps
- No published source for the "10–20% value capture" rule.
- No GCC/UAE churn case study with numbers found.
- No SME-specific (20–200 staff) churn case study with audited numbers found; most cases are large enterprises or vendor marketing.
- No case studies found for **sales forecasting** value at SMEs in this session.

## 5. Price anchoring and packaging (good/better/best) for services

### Takeaway
The standard advice (Ramanujam & Tacke, "Monetizing Innovation", Simon-Kucher) is to design the offer around the price: talk about willingness to pay early, then build 2–3 tiers using "leaders" (must-haves), "fillers" (nice extras) and leaving out "killers" (features few want that put buyers off). Three tiers are a starting point; the middle tier is usually the target.

### Cited Findings
- Monetizing Innovation core idea: design the product around the price, not price after building. Leaders = must-have features with high willingness to pay; fillers = moderately valued extras; killers = features that push buyers away if bundled. **[book summaries]** — [Yevgeniy Brikman notes](https://www.ybrikman.com/blog/2023/04/01/monetizing-innovation/); [Graham Mann notes](https://grahammann.net/book-notes/monetizing-innovation-georg-tacke-madhavan-ramanujam)
- Rule-of-thumb from summaries: a "killer" is a feature valued by under 20% of customers and actively not valued by over 20%; a healthy good/better/best set has under 30% choosing "good" and over 70% choosing better/best. **[weak: from summaries, not checked against the book]** — [wondelai skill summary](https://raw.githubusercontent.com/wondelai/skills/main/monetizing-innovation/SKILL.md)
- Simon-Kucher on AI: AI-enabled packages reportedly carried about a 30% price premium; buyers will pay when productivity gains are obvious (e.g., 40–50%). — [Simon-Kucher PDF](https://www.simon-kucher.com/sites/default/files/perspectives-files/2026_WP_Monetizing%20GenAI%20and%20AI%20Agents_Simon-Kucher.pdf)
- Simon-Kucher: you "can't simply peg your price to competitors; you have to justify it through economics and alternatives." — [Simon-Kucher PDF](https://www.simon-kucher.com/sites/default/files/perspectives-files/2026_WP_Monetizing%20GenAI%20and%20AI%20Agents_Simon-Kucher.pdf)
- Agency retainer guidance: 6–12-month commitments commonly get discounted rates. **[weak: vendor blog]** — [Abbacus Technologies](https://www.abbacustechnologies.com/?p=19083)

### Inferences
- Possible DCLab tiers (illustrative, my synthesis; prices use the ranges in section 2):
  - **Good — "Churn watch"** (AED ~5,000/month [$1,360]): one model (churn), monthly refreshed at-risk list, short monthly report.
  - **Better — "Churn + sales"** (AED ~9,000/month [$2,450]): churn + sales forecast, weekly lists, holdout-measured results report, one review call per month. Intended main tier.
  - **Best — "Decision partner"** (AED ~15,000/month [$4,080]): adds more use cases, CRM integration, quarterly business review, and an optional capped performance bonus tied to holdout-measured saved revenue.
- Anchors to show buyers: (1) a Dubai data-scientist hire (~AED 16–21k/month salary only); (2) fractional expert (~AED 36–51k/month); (3) revenue at risk from churn in their own numbers (from the audit). The audit's value estimate is the most persuasive anchor because it uses the buyer's own data.
- Annual prepay or 6–12-month commitment discount (e.g., 10–15%) improves DCLab's cash flow; consistent with agency practice, but the discount size is my assumption.

### Gaps
- No GCC-specific evidence on how SME buyers respond to tiered service packages or anchoring.
- Good/better/best tier-mix numbers come from book summaries, not from the book itself or a survey.
