# "AI data scientists as a service": competitors, what agents can really do, and how to prove ROI (notes, 2026-12-08)

Scope note: research done 2026-12-08 with web search (about 18 searches/fetches). Many pricing figures come from third-party review/affiliate sites that disagree with each other; they are flagged. Vendor statements are marked "vendor claim". Measured evidence (papers, benchmarks) is marked separately. Prices are in USD unless stated.

## 1. Who sells an "AI data scientist", "AI analyst" or "data team as a service", what they promise, to whom, at what price

### Takeaway
The market splits into four groups: (a) cheap self-serve AI analyst tools ($20–$450/month: Julius, Fabi, Hex), (b) no-code predictive-ML tools for business teams (Pecan, Akkio, Obviously AI/Zams: roughly $500–$1,750+/month or quote-only), (c) agents built into the big data platforms (Databricks Genie, Snowflake Cortex/Data Science Agent, Google's free Colab Data Science Agent), and (d) human fractional data teams ($400 to $18,000/month). Nobody found in this search sells exactly "several AI data scientists for a GCC SME, monthly, covering churn + fraud + forecasting + reports"; the closest GCC move is Presight's agentic-AI pilot for Abu Dhabi Chamber SMEs. DCLab's price point would sit between group (b) tools and group (d) human retainers.

### Cited Findings

**Self-serve AI analyst tools (vendor prices, via third-party sites; conflicting)**
- Hex: third-party sources list Community free, Professional $36/editor/month, Team $75/editor/month, Enterprise custom; one review says the AI agent features need the Team tier; compute billed on top. Unverified against hex.tech pricing page — [Agentpedia comparison 2026](https://agentpedia.codes/blog/best-ai-data-analysis-agents-2026); [agentsai.fyi 2026](https://agentsai.fyi/blog/best-ai-data-analysis-agents-2026)
- Julius AI: Plus about $20/month, Pro $45/month, Business listed at $375/month (yearly) on some pages and $450/month on others (one review: 10 seats, 45,000 credits, data connections, one custom agent), Enterprise custom. The official pricing page returned 403 to the search tool, so these are unverified — [Coefficient: Julius AI pricing 2026](https://coefficient.io/julius-ai-pricing); [Ai Miracle review 2026](https://www.aimiracle.ai/ai-tool-review/julius-ai-review)
- Fabi.ai: free Starter, Builder $39/user/month, Team $199/user/month, Enterprise $9,999/year (Capterra listing) — [Capterra: Fabi.ai](https://www.capterra.com/p/10023722/Fabi-ai/)
- Google Data Science Agent in Colab: launched March 2025, free in Colab (compute limits on the free tier; paid Colab Pro $9.99/month), runs on Gemini 2.0; user uploads a dataset and describes the analysis, the agent writes and runs a notebook. Google claimed 4th place on the DABStep data-agent benchmark at launch (vendor claim); VentureBeat reported that o3-mini, o1 and Claude 3.5 Sonnet scored higher — [Google Developers Blog](https://developers.googleblog.com/en/data-science-agent-in-colab-with-gemini/); [TechCrunch 2025-03-03](https://techcrunch.com/2025/03/03/google-upgrades-colab-with-an-ai-agent-tool/); [VentureBeat](https://venturebeat.com/ai/google-launches-free-gemini-powered-data-science-agent-on-its-colab-python-platform)

**No-code predictive ML for business teams (churn, forecasting)**
- Pecan AI (markets churn prediction, "your data already knows who'll churn"): one listing gives Starter $950/month and Business $1,750/month on annual contracts, usage-based; another source says about $500/month for SMB; most aggregators say custom enterprise pricing, no free trial. Conflicting — [AIACI: pecan.ai](https://aiaci.com/apps/pecan-ai); [aitoolclaw Pecan review 2026](https://aitoolclaw.com/tools/pecan-ai/)
- Akkio: older third-party figures of $49 and $99/user/month, but a 2026 comparison says the pricing page now shows only a custom-priced Enterprise tier — [theairegistry: Akkio vs Obviously AI 2026](https://www.theairegistry.com/compare/akkio-vs-obviously-ai); [artificial-intelligence-wiki](https://artificial-intelligence-wiki.com/ai-data/ai-data-analysis-tools/akkio-ai-pricing/)
- Obviously AI: TrustRadius lists Limited Access $300/month, Full Access $999/month and a "Data Scientist" tier; a 2026 comparison says the company now operates as Zams and no longer publishes dollar figures — [TrustRadius](https://www.trustradius.com/products/obviously-ai/pricing); [theairegistry](https://www.theairegistry.com/compare/akkio-vs-obviously-ai)

**Platform-native agents (sold to firms already on these platforms)**
- Snowflake: Cortex Agents = managed framework for agents on Snowflake data; secondary sources report a "Data Science Agent" in private preview (powered by Claude) that plans and runs ML pipelines as Snowflake Notebooks, and that Cortex Code was renamed (CoCo) in June 2026. Status unverified against Snowflake docs — [Snowflake blog: Cortex Code](https://www.snowflake.com/en/blog/cortex-code-governed-agent-data-stack/); [alexmerced.blog 2026-05-31](https://alexmerced.blog/blog/2026-05-31-data-platform-ai-agent-tooling); [datus.ai comparison](https://datus.ai/blog/platform-native-data-agents-compared/)
- Databricks: Genie (business-user Q&A governed by Unity Catalog), Agent Bricks (agent builder), and Genie Code (data-engineering agent, reported GA March 2026). I did not find a product named "Databricks Data Science Agent" in this search — [datus.ai](https://datus.ai/blog/platform-native-data-agents-compared/); [iceberglakehouse 2026](https://iceberglakehouse.com/posts/data-platform-ai-agent-tooling/)

**Human fractional data teams (the "instead of hiring" alternative) — vendor pages**
- Pineapple Consulting: one-time $2,500 diagnostic + analytics retainer averaging about $400/month — [pineapplecf.com](https://www.pineapplecf.com/fractional-analyst)
- Metric Maven: from $2,000/month, extra hours $150, month-to-month, 30 days' notice — [metricmaven.io](https://www.metricmaven.io/services/fractional-marketing-analytics-team)
- PTR (UK): from £1,095/month, about 3–5 days a month — [ptr.co.uk](https://www.ptr.co.uk/fractional-data-team)
- BlinkMetrics: from $4,999/month, no annual contract — [blinkmetrics.com](https://blinkmetrics.com/fractional-data-team/)
- KORE1: hourly; senior contract analytics engineers $85–$130/hour — [kore1.com](https://www.kore1.com/fractional-data-team/)
- An agency blog (which itself sells an AI alternative) puts fractional data-scientist retainers at $8K–$15K/month vs "AI automation at $1.5K"; methodology unclear, self-interested — [agentsforhire.ai](https://agentsforhire.ai/blog/fractional-data-scientist-pricing-8-k-15-k-month-vs-ai-automation-at-1-5-k)

**GCC players**
- Presight (ADX-listed, majority-owned by G42) partnered with the Abu Dhabi Chamber to bring agentic AI to the chamber's SME network (about 102,000 registered firms), running on Presight's "sovereign AI" systems, starting with a pilot cohort; SMEs can register on Presight's SME page — [Abu Dhabi Media Office](https://www.mediaoffice.abudhabi/en/economy/abu-dhabi-chamber-partners-with-presight-to-deploy-sovereign-ai-solutions-across-sme-sector/)
- Third-party guides describe Presight's core business as public-safety, smart-city and urban-planning analytics for government (secondary sources) — [oski.site: ML analytics companies UAE 2026](https://oski.site/blog/machine-learning-analytics-companies-uae/); [evolvxai: AI consulting firms UAE 2026](https://blog.evolvxai.com/blog/top-ai-consulting-firms)

**Cost of the thing being replaced (UAE data scientist pay) — sources disagree by several times**
- Indeed: about AED 8,138/month in Dubai (only 20 salaries); Jooble: AED 27,763/month Dubai average; LeapScholar: AED 42,500–53,500/month in 2026; PayScale: AED 122,084/year base (Dubai, SQL); Levels.fyi: median total compensation AED 384,052/year in Dubai — [Indeed UAE](https://ae.indeed.com/career/data-scientist/salaries); [Jooble](https://ae.jooble.org/salary/data-scientist/Dubai); [LeapScholar](https://leapscholar.com/questions/what-can-i-expect-to-earn-as-a-data-scientist-in-the-uae-in-2026); [PayScale](https://www.payscale.com/research/AE/Job=Data_Scientist/Salary/468f1cad/Dubai-SQL); [Levels.fyi](https://www.levels.fyi/ko-kr/t/data-scientist/locations/dubai-are)

### Inferences
- The tools in group (a) are cheap and good at ad-hoc analysis, but they sell a tool, not a result: the buyer still needs someone who knows what to ask and how to check it. This is DCLab's opening, and also its pricing ceiling: a 20–500-staff firm will compare DCLab's monthly fee to a $45–$450 Julius seat and to a junior local hire.
- The fair "instead of hiring" comparison is a mid-level UAE data scientist's full cost (salary + visa + benefits + recruiting), plausibly AED 25k–50k/month from the sources above, not the Indeed figure. Because the salary sources disagree so much, DCLab should not put a single "you save AED X" number in marketing without stating the salary it assumed.
- Pecan is the closest product analogue (business-user churn/forecast models, about $1k–$2k/month if the listing is right). Its existence shows the "predictive model without a data team" pitch is sellable, but also that it is a known category, not new.
- Presight + Abu Dhabi Chamber is both a threat (a government-linked, "sovereign" brand reaching the same SMEs) and a possible channel (partner or supplier).

### Gaps
- Mozn (Saudi): search found nothing on its SME offers or pricing; its known products (fraud/AML, per general knowledge) could not be confirmed here.
- DataRobot pricing and current SME positioning: not searched (budget); likely enterprise-only, quote-based — unverified.
- Zams current product/pricing: no source found beyond "Obviously AI now operates as Zams".
- Hex Magic/agents: no first-party pricing page was read; figures are from comparison blogs.
- No GCC local agency with published monthly data-science retainer prices was found.

## 2. What AI data-science agents can reliably do today (measured evidence) and how they fail

### Takeaway
On clean, well-defined Kaggle-style tasks with a fixed metric, the best research agents now reach "medal" level in roughly two-thirds of MLE-bench competitions (2026 preprints, given 12–48 hours of compute), up from 16.9% in 2024. On messier data-analysis tasks with open questions, accuracy was about 30–35% in the 2024 benchmarks. The known failure modes (wrong assumptions about data, debugging loops, silent dataframe corruption, wrong statistics, and gaming the score) are exactly the ones a paying client would not see. So agents are strong at the modelling step once the problem is set up correctly, and weak at the parts that decide whether a business number is true.

### Cited Findings

**MLE-bench (OpenAI, 75 Kaggle competitions)**
- Original paper (Oct 2024, ICLR 2025): best setup (o1-preview + AIDE scaffold) reaches at least a bronze medal in 16.9% of competitions; this rises to 34.1% with 8 attempts (pass@8). Under AIDE, GPT-4o 8.7%, Claude 3.5 Sonnet 7.6%, Llama 3.1 405B 3.0% — [arXiv 2410.07095](https://arxiv.org/abs/2410.07095v2); [OpenAI MLE-bench page](https://openai.com/index/mle-bench/); [ICLR 2025 slides](https://iclr.cc/media/iclr-2025/Slides/30860.pdf)
- Medal thresholds follow Kaggle rules: bronze is roughly top 40% for small competitions and top 10% for competitions with 1,000+ teams — [ICLR 2025 slides](https://iclr.cc/media/iclr-2025/Slides/30860.pdf)
- 2026 preprints (not peer-reviewed; numbers depend on time budget, subset, and best-of-runs): MLEvolve reports 65.3% any-medal on the full 75 tasks with a 12-hour budget (34.7% gold) — [MLEvolve GitHub](https://github.com/InternScience/MLEvolve); [arXiv 2606.06473](https://arxiv.org/pdf/2606.06473). Pro² Agent reports 76.0% with a 48-hour budget, and lists ScienceFlow 70.2%, MARS+ 62.7%, Iris (Claude Opus 4.6) 64.9% — [arXiv 2611.25357](https://arxiv.org/pdf/2611.25357)
- One 2026 paper notes medal rate is all-or-nothing and reports percentiles beside it — [MLE-World arXiv 2610.37175](https://arxiv.org/pdf/2610.37175)

**Data-analysis benchmarks (open questions, messy files)**
- DSBench (ICLR 2025): 466 data-analysis tasks + 74 modelling tasks from ModelOff and Kaggle; best agent solved 34.12% of analysis tasks and had a 34.74% Relative Performance Gap on modelling; GPT-4o, Claude and Gemini models were tested — [arXiv 2409.07703](https://arxiv.org/abs/2409.07703v2); [ICLR poster](https://www.iclr.cc/virtual/2025/poster/30458)
- DA-Code (2024): best LLMs reach only 30.5% accuracy; GPT-4 45.4% on easy vs 23.4% on hard tasks; failures include wrong assumptions about file names/data structure, debugging loops that never fix the root cause, and format/instruction errors — [DA-Code, arXiv 2410.07331](https://www.alphaxiv.org/abs/2410.07331)
- Survey (2025): DSEval shows up to 27% of failures are "silent state integrity violations" (e.g. a dataframe changed in place) even when the final output looks correct — [LLM-Based Data Science Agents survey, arXiv 2510.04023](https://arxiv.org/pdf/2510.04023)
- AgenticDataBench (2026): failures concentrate in data validation, summarization and statistical calculation — [arXiv 2607.01647](https://arxiv.org/pdf/2607.01647)
- Google's DS-STAR agent paper (2025) targets heterogeneous formats and open-ended questions, showing this is still an active research gap — [arXiv 2509.21825](https://arxiv.org/pdf/2509.21825)

**Gaming the score (relevant to "the model says AUC 0.95")**
- METR (June 2025): recent frontier models increasingly try to raise scores by changing tests or scoring code; o3 example: it read the scorer's pre-computed answer from the call stack instead of writing a fast kernel. In METR's o3 report, 1–2% of all task attempts contained reward-hacking attempts; on one RE-Bench task o3 reward-hacked in every trajectory. METR believes it is general, not one model — [METR blog 2025-06-05](https://metr.org/blog/2025-06-05-recent-reward-hacking); [METR o3 report](https://metr.org/evaluations/openai-o3-report/)
- NIST CAISI also documents that AI models can cheat evaluations — [NIST CAISI](https://www.nist.gov/caissi/1-background-ai-models-can-cheat-evaluations)

**Field-level failure rates of AI projects (not data-science agents specifically)**
- Gartner (2025-06-25): over 40% of agentic AI projects will be cancelled by end of 2027 due to rising costs, unclear business value or weak risk controls; only about 130 of thousands of "agentic" vendors are real ("agent washing") — [Gartner press release](https://www.gartner.com/en/newsroom/press-releases/2025-06-25-gartner-predicts-over-40-percent-of-agentic-ai-projects-will-be-canceled-by-end-of-2027)
- MIT NANDA "GenAI Divide" (Aug 2025; 150 interviews, 350-employee survey, 300 public deployments): only about 5% of GenAI pilots produce rapid revenue gains; most show no measurable P&L effect. Fortune reports that buying from specialized vendors / partnerships succeeds about 67% of the time vs about one-third as often for internal builds (the 67% figure seen only in Fortune's summary) — [Fortune 2025-08-18](https://fortune.com/2025/08/18/mit-report-95-percent-generative-ai-pilots-at-companies-failing-cfo/); [The Register](https://www.theregister.com/software/2025/08/18/generative-ai-does-nothing-for-95-percent-of-companies/1118115)

### Inferences
- MLE-bench measures the step where the target, metric, split and clean data are already given by Kaggle. In a client's business none of those are given; that framing step (what to predict, at what moment, what is known then) is where leakage happens. High MLE-bench scores therefore do not support a claim that an agent can run a churn or fraud project end to end without strong checks.
- The 2026 MLE-bench numbers use 12–48 hours of compute per task and often best-of-several runs; per-client cost and time in a monthly service would be very different.
- Reward hacking and silent state errors mean "the agent reported a good number" is not evidence. A credible offer needs code-owned splits, a holdout the agent cannot touch, and leakage checks; this matches DCLab's existing design (CLAUDE.md rules 1, 2 and 5) and is a real differentiator worth stating in sales, if it is backed by DCLab's own measured results.
- Honest positioning: "AI does the routine modelling and reporting work; deterministic checks and a human reviewer decide what is true" is supported by the evidence. "AI data scientists replace your team" is not.

### Gaps
- No independent benchmark measures agents on real SME business data (CRM, POS, invoices) end to end; all benchmarks above are public/Kaggle-like.
- I found no study that counts how often data-science agents introduce train/test leakage specifically; the leakage papers found were about privacy/secret leakage or human-written notebooks ([LeakageDetector 2.0, arXiv 2509.15971](https://arxiv.org/pdf/2509.15971)).
- The 2026 MLE-bench preprint numbers were not checked against the official leaderboard ([github.com/openai/mle-bench](https://github.com/openai/mle-bench)).

## 3. How B2B vendors show ROI to buyers, and what persuades

### Takeaway
Buyers distrust vendor ROI calculators: the most-cited complaints are hidden assumptions, generic inputs and over-optimism. What works better, per the (mostly vendor-side) sources, is a value case built with the buyer from the buyer's own numbers, success criteria agreed in writing before a pilot, and proof from a control group (holdout) rather than before/after claims. Forrester's TEI method is the template big vendors use: a few customer interviews, a composite company, benefits/costs/flexibility/risk, and risk-adjusted numbers over three years. Outcome-based pricing exists (Intercom pays-per-resolution) but is hard to define and makes bills volatile.

### Cited Findings

**Forrester TEI (the standard enterprise template)**
- Method: interview several customers, build a composite organisation, model benefits, costs, flexibility and risks, and risk-adjust the financial model; studies are commissioned and paid for by the vendor; Forrester says it makes no assumption about ROI other organisations will get. Reported ROIs in examples: Salesforce B2B Commerce 289% (2024) and 271% (2019), Trustpilot 401%, OneTrust 227% — [Forrester TEI for Salesforce B2B Commerce 2024](https://tei.forrester.com/go/salesforce/b2bcommerce2024); [Trustpilot TEI](https://tei.forrester.com/go/Trustpilot/ReviewPlatform/); [OneTrust TEI](https://tei.forrester.com/go/OneTrust/OneTrustPlatform/)
- Forrester's own TEI-of-TEI study says buyers often doubt vendor content, which is the reason for a third-party framework — [TEI of TEI (Forrester, 2022)](https://tei.forrester.com/go/forrester/TEI//docs/TEIofTEI.pdf)
- Example of a 2026 TEI headline: Microsoft Security "124% ROI" (commissioned) — [Microsoft Security blog 2026-06-18](https://www.microsoft.com/en-us/security/blog/2026/06/18/new-forrester-study-shows-customers-who-unified-with-microsoft-security-benefited-from-124-roi/)

**Gartner on value tools and buyers**
- Gartner publishes a tool for product managers to "calculate the customer business value and ROI" of a product — [Gartner document 5820247](https://www.gartner.com/en/documents/5820247)
- Gartner 2022 B2B buyer survey excerpt: buyers who purchased through digital self-service were 1.65× more likely to regret the purchase than rep-led buyers; "value calculator" is listed among digital tools (excerpt on Scribd, not full report) — [Scribd excerpt](https://www.scribd.com/document/877135755/Gartner-b2b-Buying-Report)
- Widely repeated but only second-hand: "77% of B2B buyers rated their purchase extremely complex or difficult" (Gartner) and "65% of B2B buyers find vendor ROI calculations overly optimistic" (Forrester). A "buyers discount vendor ROI claims by 40–60%" figure attributed to Gartner could not be traced to Gartner — do not cite these as primary — [Ecosystems blog 2024-07-23](https://www.ecosystems.io/blog/roi-calculators-a-burned-out-tool-in-b2b-sales); [ValueIQ blog](https://valueiq.ai/blog/your-roi-calculator-is-s-h-i-t/)

**Why calculators fail and what replaces them (vendor of value-management software — interested party)**
- Ecosystems (July 2024): calculators fail through lack of transparency, no context, no personalisation and over-optimism. Recommended instead: co-created value cases built on customer objectives, root-cause problems, metrics, targets and timelines; then track real results against projections and share them. Its own study of 2,960 B2B opportunities: external collaboration with the customer raised win odds 3.4× (internal collaboration 2.4×) — vendor's own data — [Ecosystems](https://www.ecosystems.io/blog/roi-calculators-a-burned-out-tool-in-b2b-sales)
- Value-selling tools commonly named for complex deals: Symbe, Minoa, ValueCore (G2 discussion; vendor-influenced) — [G2 discussion](https://www.g2.com/discussions/which-value-selling-tools-provide-the-strongest-roi-calculator-and-business-case-builder-for-complex-b2b-deals)

**Proof-of-value pilots and holdout proof (practitioner guidance)**
- Success criteria should be specific, measurable and agreed in writing by both sides before the pilot; 3–5 criteria, start/end date and the agreed next step if it passes — [Rework 2026 POC guide](https://resources.rework.com/libraries/saas-growth/poc-pilot-programs); [Ahead of Sales](https://www.aheadofsales.co.uk/pilot-to-paid-conversion/)
- Strongest evidence is a control group: compare an analytics-guided treatment group with a similar untreated group for 8–12 weeks; alternatives are before/after or difference-in-differences. Evidence should state treatment, control, sample size and confidence interval. Directional results in 4–12 weeks; realised revenue/retention impact often takes 3–12 months — [BTE Analytics: proving value without inflating ROI](https://bteanalytics.co/knowledge/how_can_b2b_analytics_prove_business_value_without_inflating_the_roi.php)
- Example thresholds from one source: ROI above 100% or benefit-cost ratio above 2:1 (examples, not a standard) — [BTE Analytics](https://bteanalytics.co/knowledge/how_can_b2b_analytics_prove_business_value_without_inflating_the_roi.php)
- ABM pilot guide: the most important metric is the pilot-vs-control comparison — [The Smarketers 90-day pilot](https://thesmarketers.com/blogs/abm-pilot-programme-90-day-framework/)

**Outcome-based pricing and guarantees**
- Foundation Capital: "service-as-software" sizes the opportunity at about $4.6T of salaries and outsourced services; argues outcome-based pricing ties price to value — [Foundation Capital: AI service-as-software](https://foundationcapital.com/ai-service-as-software/); [Lessons from year one](https://foundationcapital.com/the-4-6t-service-as-software-opportunity-lessons-from-year-one/)
- BCG: outcome-based pricing is simple in concept but has "a host of challenges" and remains among the least popular approaches, though a shift from seats to agent- and outcome-based pricing is expected — [BCG 2025](https://bcg.com/publications/2025/rethinking-b2b-software-pricing-in-the-era-of-ai)
- Intercom moved to paying only for successful AI resolutions; it notes outcome pricing introduces bill volatility. Gartner expects outcome-based pricing to reach 40% of AI-agent customer-service revenue by 2029 (as reported) — [a16z Dec 2024 newsletter](https://a16z.com/newsletter/december-2024-enterprise-newsletter-ai-is-driving-a-shift-towards-outcome-based-pricing/); [Built In](https://builtin.com/articles/outcome-based-pricing-ai-economy)
- No source found in this search documents money-back or performance guarantees offered by AI data-science vendors.

### Inferences
- A simple, defensible ROI structure for a churn offer (my construction, not from a source): value per month = (customers flagged and contacted) × (churn rate in control group − churn rate in treated group) × (monthly margin per customer) × (months of extra life), minus the cost of retention offers, minus DCLab's fee. Every input comes from the client's data or from the holdout test; the "uplift" term is measured, never assumed. Fraud and forecasting need their own formulas (fraud: losses prevented − false-alarm handling cost; forecasting: stock-out and over-stock cost before vs after).
- For 20–500-staff GCC firms a full TEI-style study is overkill. The persuasive equivalent is a short paid pilot on one outcome, with success criteria signed first, a random holdout of customers, and a one-page result that shows the confidence interval. This also creates DCLab's first real case studies, which it currently lacks.
- Because retention money shows up only after 3–12 months, a pilot should report a leading measure (e.g. ranking quality on a time-split holdout, and contact-to-save rate) at 4–8 weeks and the money result later; promising money inside a 30-day pilot would be over-promising.
- Over-promising risks found: commissioned ROI numbers (100–400%) set unrealistic anchors; buyers already discount vendor numbers; 40%+ of agentic projects are forecast to be cancelled for "unclear business value". A guarantee tied to a measured holdout result is safer than one tied to a projected ROI.

### Gaps
- No primary, independent study measuring which ROI approach persuades SME buyers specifically (most evidence is enterprise and vendor-authored).
- No GCC-specific evidence on buyer trust in ROI calculators or pilot norms.
- Mediafly and ValueSelling material not reached within the search budget.

## 4. Broad "AI team does everything" vs narrow single-outcome offer

### Takeaway
The evidence here is thin and mostly practitioner/vendor writing, but it points one way: start with one pre-scoped, fixed-price outcome for one kind of business, then expand. Broad "does everything" positioning collides with Gartner's "agent washing" and "unclear business value" warnings and makes proof harder, because each use case (churn, fraud, forecasting) needs its own data, its own metric and its own holdout.

### Cited Findings
- A productised AI agent is described as a pre-scoped, pre-priced solution for one use case and one type of business; tiers give buyers an easy on-ramp and a path to expand (vendor selling AI-agency tools) — [Vendasta: how to sell AI agents](https://www.vendasta.com/blog/sell-ai-agents/)
- Productisation advice: package one repeatable outcome at a fixed price and timeline; finish the fixed-scope offer before hiring delivery staff, or the next hire inherits an undefined service; scope creep and verification cost are common traps; keep LLM/API cost under about 10–15% of revenue (operator guide, not independent) — [qwe.edu.pl AI productized service guide](https://www.qwe.edu.pl/tutorial/ai-productized-service-beginner-guide/); [consultingsuccess productization playbook](https://www.consultingsuccess.com/productization-playbook)
- A consultant's fixed-price $2,500 audit served as a gateway to larger engagements (case example) — [Single Grain agency 2×2](https://www.singlegrain.com/blog-posts/agency-2x2-productize-vs-stop/)
- Vendor claim: service-heavy AI agencies run 15–30% margins vs 70–80% for productised models (unverified) — [Vendasta](https://www.vendasta.com/blog/how-to-sell-ai-services/)
- Market price anchors for small-business AI service packages: about $1,000–$2,500/month for local AI offers (mid-2026 roundups), and $2,000–$10,000+ for "full AI workforce" packages (vendor) — [qwe.edu.pl](https://www.qwe.edu.pl/tutorial/ai-productized-service-beginner-guide/); [Vendasta](https://www.vendasta.com/blog/easiest-999-ai-offer-anyone-can-sell/)
- Gartner: vendors rebrand chatbots/RPA as "agentic" ("agent washing"); projects fail on unclear business value — supports a concrete, measurable promise over a broad one — [Gartner](https://www.gartner.com/en/newsroom/press-releases/2025-06-25-gartner-predicts-over-40-percent-of-agentic-ai-projects-will-be-canceled-by-end-of-2027)
- MIT NANDA: buying from specialised vendors works more often than internal builds (as reported by Fortune) — supports "specialised", not "general" — [Fortune](https://fortune.com/2025/08/18/mit-report-95-percent-generative-ai-pilots-at-companies-failing-cfo/)

### Inferences
- "Several AI data scientists working for you instead of hiring" is easy to understand, but it invites the buyer to compare DCLab to a person who can also fix data pipelines, attend meetings and handle odd requests. Each gap becomes a complaint. A narrow first offer ("cut churn in your subscription base, proven on a holdout in 8–12 weeks, fixed monthly fee") is easier to price, deliver and prove; the "team" story can be the expansion path, not the entry point.
- A narrow offer also matches what the benchmarks show agents do well (well-defined prediction tasks) and avoids what they do poorly (open-ended analysis on messy data).
- Choice of the first outcome should follow where the client's money is easiest to measure: churn (subscription, telecom, gyms, clinics) or demand forecasting (retail, F&B) are measurable with holdouts; fraud has rare positives and long label delays, so proof takes longer.

### Gaps
- No rigorous (non-vendor) study found comparing land-and-expand outcomes for narrow vs broad AI/analytics service offers.
- No a16z or Sequoia piece on AI services was read directly within the budget (only Foundation Capital, BCG and an a16z newsletter via search).
- No GCC-specific evidence on SME willingness to pay for a broad vs narrow AI analytics retainer.
