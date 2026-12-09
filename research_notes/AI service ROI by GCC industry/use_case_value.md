# Measured money value of common ML prediction use cases for SMEs (uplift figures for an ROI calculator)

Scope note: about 17 searches and fetches (2026-12-08). Every figure below carries its source and an evidence grade:
- **[RCT]** randomised trial or randomised field experiment with a control group
- **[QE]** quasi-experiment (synthetic control, matched cohort, before/after with a comparison)
- **[CONSULT]** consulting-firm aggregate (McKinsey etc.), method not disclosed
- **[VENDOR]** vendor case study or marketing page, self-reported, not audited
- **[2ND]** secondary or aggregator page; I could not open the primary source

Most search results were summaries. Where I did not open the primary paper, the line says so.

## 1. Churn prediction and retention campaigns

### Takeaway
The best evidence (randomised field experiments in telecom) says a churn *score* alone does not save customers. A retention *campaign* does that, and it can backfire. Targeting by "who responds to the offer" (uplift) cut churn by about 4 to 9 percentage points in one study. Targeting the highest-risk customers was sometimes useless or harmful. An ROI calculator should assume a modest effect and insist on a held-back control group.

### Cited Findings
- Ascarza (2018), "Retention Futility: Targeting High-Risk Customers Might Be Ineffective", *Journal of Marketing Research* 55(1). Two field experiments (a wireless provider and a membership organisation) combined with machine learning. Customers with the highest churn risk were not the best targets. The paper recommends targeting by sensitivity to the intervention. [RCT] — [HBS faculty page](https://www.hbs.edu/faculty/Pages/item.aspx?num=60557); [Columbia summary](https://business.columbia.edu/insights/chazen-global-insights/some-customers-are-best-left-alone)
- A secondary summary says that targeting by sensitivity to the offer, instead of churn risk, reduced churn by **4.1 to 8.7 percentage points**. It also says targeting the most likely defectors sometimes *increased* churn. The HBS summary mentions over 14,000 customers in the experiments. The summary text was garbled, so check the paper before quoting this range. [RCT, 2ND] — [AMA award release 2023](https://www.ama.org/press-releases/eva-ascarza-receives-2023-weitz-winer-odell-award-for-retention-futility/); [MSI presentation](https://www.msi.org/presentations/retention-futility-why-targeting-high-risk-customers-might-be-ineffective/)
- Ascarza, Iyengar & Schleicher (2016), "The Perils of Proactive Churn Prevention Using Plan Recommendations", *JMR* 53, pp. 46–60. **65,000** customers of a South American wireless provider were randomised. Churn over 3 months was **about 6% in control and about 10% in the treated group**. The proactive retention offer *raised* churn. [RCT] — [Columbia Business School](https://business.columbia.edu/faculty/research/perils-proactive-churn-prevention-using-plan-recommendations-evidence-field); [Wharton Knowledge](https://knowledge.wharton.upenn.edu/article/why-retention-plans-dont-work/)
- Devriendt, Berrevoets & Verbeke (2021) studied a financial-services retention campaign with **200,903 customers**. Per a secondary write-up, uplift models beat plain predictive models and improved campaign profitability. I did not open the original paper and found no effect size. [2ND] — [ScienceDirect, B2B churn uplift paper](https://www.sciencedirect.com/science/article/am/pii/S0019850121001930)
- Insurance: an arXiv paper models a large insurer's *randomised* retention campaign (treatment against control) with Qini-based uplift regression. The snippet gave no money figure. [RCT, effect size not extracted] — [arXiv 1911.12474](https://arxiv.org/pdf/1911.12474)
- Practitioner view: a churn model alone cannot show whether a campaign works. A random group must be held back and given nothing. [opinion] — [HackerNoon](https://hackernoon.com/why-churn-prediction-models-fail-at-customer-retention)

### Inferences
- Put a **conservative, ranged** retention uplift in the calculator. For example, 0 to 5 percentage points of churn avoided among *treated* customers, with 0 as a real possible outcome. Then compute: customers kept × monthly margin × remaining months − offer cost.
- DCLab's churn product should ship as **"score + campaign + 10–20% holdout"**. The holdout gives the client a measured number after one cycle (typically one renewal or billing period, about 1–3 months). That number is more credible than any figure from the literature.
- Uplift targeting (whom the offer changes) is a selling point over "risk score" vendors. It is backed by peer-reviewed field evidence.

### Gaps
- I found no randomised, published churn-campaign results for gyms, SaaS, GCC banks or insurance renewals with money figures.
- I found no 2022–2026 RCT with a revenue-kept figure. The strongest studies are from 2016–2021.

## 2. Demand and sales forecasting (retail, grocery, F&B, pharmacies)

### Takeaway
The most-quoted figures are McKinsey's: AI forecasting cuts forecast error by **20–50%** and lost sales or unavailability by **up to 65%**. Agentic planning pilots cut on-hand inventory by **20–30%**. These are consulting aggregates without a published method. Vendor case studies claim 35–60% fewer stockouts and 20–30% lower inventory cost, none audited. The only rigorous public benchmark (M5) shows ML beats simple methods, but by modest margins. Food-waste AI in hotel kitchens (Winnow) has the strongest GCC-specific numbers: **42–72% less waste**, vendor-reported.

### Cited Findings
- McKinsey (2022), "AI-driven operations forecasting in data-light environments": AI forecasting in supply chains can reduce errors by **20–50%**, which translates into up to **65%** fewer lost sales and less product unavailability. [CONSULT] — [McKinsey](https://www.mckinsey.com/capabilities/operations/our-insights/ai-driven-operations-forecasting-in-data-light-environments); repeated by [Oracle UAE page](https://www.oracle.com/ae/scm/ai-demand-forecasting/)
- McKinsey, "Reinventing business planning with agentic AI": forecast accuracy improved by **15–20 percentage points**, and on-hand inventory fell **20–30%** in the first wave of implementations. [CONSULT] — [McKinsey QuantumBlack](https://www.mckinsey.com/capabilities/quantumblack/our-insights/reinventing-business-planning-with-agentic-ai)
- M5 competition (Walmart data, 2020): simple benchmark methods such as exponential smoothing beat about **92.5%** of teams. The top teams all used ML, and LightGBM was the most used tool. So ML wins only when done well. [benchmark, 2ND] — [Medium/Analytics Vidhya](https://medium.com/analytics-vidhya/predicting-the-future-with-learnings-from-the-m5-competition-d54e84ca3d0d); [Columbia write-up](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf). I did not get the official % gain over benchmark. It is in Makridakis, Spiliotis & Assimakopoulos, "The M5 Accuracy competition: Results, findings and conclusions" (*IJF* 2022).
- A 2026 preprint reruns M5's final 28 days: LightGBM scores **0.551** against **0.565** for a simple average (lower is better). This is a gain of only about 2.5% on that metric. [academic preprint] — [arXiv 2610.25170](https://arxiv.org/pdf/2610.25170)
- Academic SME case (2026, *Future Business Journal*/Springer): a mid-size Brazilian construction-supplies distributor using Amazon Forecast or SageMaker Canvas. It set targets of **−20% excess inventory** and **−15% shortages** within 1 year. These are targets, not results. [academic, target] — [Springer](https://link.springer.com/article/10.1186/s43093-026-00807-8)
- Vendor claims: a retail platform reports **−30% inventory cost and −55% stockouts** ([Hyperlink InfoSystems](https://www.hyperlinkinfosystem.com/case-study/ai-demand-forecasting-retail-inventory-cost-reduction)). A multi-location retailer reports **−38% stockouts and −27% excess inventory** ([Calidad](https://calidadtechnolab.com/case-studies/ml-powered-inventory-forecasting-platform-for-retail-business/)). A US apparel brand reports **−28% inventory cost and about −50% stockouts** ([Cor Advance](https://www.coradvancesolutions.com/case-studies/ai-demand-forecasting-apparel-brand-inventory-costs)). [VENDOR, unaudited]
- Food waste, hotels (Winnow, an AI bin camera plus production forecasting, close to DCLab's F&B use case):
  - Hilton "Green Ramadan" (2023): **61%** less food waste across three properties, including Dubai and Riyadh. A 2024 expansion across Middle East and Africa added a further **21%**. [VENDOR] — [Winnow Hilton case study PDF](https://www.winnowsolutions.com/hubfs/2024/Case%20Studies/Hilton%E2%80%99s%20Green%20Ramadan%20Case%20Study%20%20(1).pdf?hsLang=en) (the PDF text is images; figures are from the search snippet); [TriplePundit 2025](https://triplepundit.com/story/2025/hilton-hotel-food-waste-ai/824446)
  - Winnow 2024–25 impact report: an average of **−42% food waste in the first 6 months** across partners. An academic paper cites a **53%** average across Winnow customers. [VENDOR] — [Winnow Impact Report 2024-25](https://650776.fs1.hubspotusercontent-na1.net/hubfs/650776/2025/Winnow%202024-25%20Impact%20Report.pdf?hsCtaAttrib=191294302227); [PMC review](https://pmc.ncbi.nlm.nih.gov/articles/PMC11799730/)
  - Emaar Hospitality (12 Middle East properties): **−72% waste, about US$350,000 saved**. InterContinental Fujairah: **over 50% less in 6 months**. Grosvenor House and Hilton Dubai Jumeirah: about **−70%** each (older articles). [VENDOR, 2ND] — [Hotel Dive](https://www.hoteldive.com/news/ai-assisted-kitchen-solution-to-reduce-food-waste/649553/); [Euronews 2022](https://www.euronews.com/next/2022/12/07/food-for-thought-how-ai-is-reducing-waste-in-restaurants)
- Carrefour Group (global, not MAF): **−40% food waste by 2022 against 2016**, with an AI/ML order-proposal tool in SAP. A trade article ties the drop to AI; Carrefour's own reports do not isolate AI's share. [2ND] — [ERP Today](https://erp.today/realizing-ai-in-retail/)

### Inferences
- For the ROI calculator, a defensible SME default is a **10–30% cut in forecast error** against the client's current method. That leads to **10–25% less safety stock** and a noticeably lower stockout rate. Treat McKinsey's 50%/65% as a ceiling, not a default.
- The money is in inventory carrying cost (often 20–30% of inventory value a year; this is a general rule of thumb, not sourced here), lost margin on stockouts, and waste on perishables.
- Winnow's waste cuts come partly from **measuring** (staff behaviour once waste is weighed), not only from prediction. DCLab should not claim them for forecasting alone.
- Time to value: forecasting needs a back-test at once (week 1–4). Inventory effects show after 1–2 replenishment cycles. McKinsey and Winnow speak of first-wave or 6-month results.

### Gaps
- I found no randomised (store-level A/B) forecasting study with money figures. No pharmacy-specific or restaurant (non-hotel) figures. No RELEX or Blue Yonder case numbers were extracted.
- Majid Al Futtaim: I found only a **target** (−30% carbon and food waste by 2027), not a measured AI result. [MAF press release, via search snippet](https://www.godubai.com/1/178558/LatestPR.asp)

## 3. Fraud and abuse detection (payments, e-commerce, claims, delivery, refunds)

### Takeaway
The public numbers are almost all vendor case studies. They show chargebacks cut by **47–99%** and approval rates up **2–6%**. These come from big fraud-network vendors with cross-merchant data, which an SME-focused service will not have. Careem (GCC) reports a **60% precision increase** from moving rules to ML for payment holds, measured in shadow mode, with no money figure published.

### Cited Findings
- Forter, TGI Fridays: chargeback rate fell to **0.28% (about −90%)** and approval rose to **97.2% (+6%)**. Koio: **99.4% approval, 0.02% chargebacks**. [VENDOR] — [casestudies.com TGI Fridays](https://www.casestudies.com/company/forter/case-study/forter-slashes-chargeback-rate-by-90); [Koio](https://www.casestudies.com/company/forter/case-study/koio-boosts-approval-rate-to-994-with-forter)
- Riskified, Dabble: chargebacks went from **over 1% to 0.19% (−81%)**, with approval up. Another client: **+2% approval**. [VENDOR] — [Riskified](https://riskified.com/chargeback-guarantee/); [Riskified clients](https://www.riskified.com/clienti/)
- Sift: **−47% chargebacks** (unnamed) and a **99% chargeback-rate reduction for ChowNow** (no baseline). doxo had an accepted payment-fraud rate of **0.18 basis points** in 2023. [VENDOR] — [Sift payment protection](https://sift.com/platform/payment-protection/); [doxo case](https://sift.com/resources/case-studies/doxo-case-study/)
- **Careem (UAE, Jan 2024)**: an ML model replaced rules for pre-authorisation "temporary holds" on card trips (unpaid trips from stolen or fake cards, or insufficient funds). It reported a **60% increase in precision** at a recall of at least 0.9, plus fewer complaints and lower losses (no figure). It was tested in shadow mode, then rolled out gradually. Precision here means: of the trips put on hold, the share that really were risky. So a 60% precision gain means far fewer good customers are blocked. [company engineering blog, method partly described] — [Careem Engineering](https://engineering.careem.com/posts/temporary-holds-leveraging-machine-learning-models-to-reduce-fraud-while-improving-customer-experience)
- Careem with AWS Neptune (2021): graph-based identity linking let it block fake accounts *before* fraud, instead of after. No outcome figure in the excerpt. [VENDOR (AWS)] — [AWS case study PDF](https://d1.awsstatic.com/onedam/marketing-channels/website/aws/en_US/product-categories/databases/case-studies/software-internet/careem-neptune-fraud%20detection-case-study.pdf)

### Inferences
- For an SME calculator, model fraud value as two parts: (a) losses avoided, as a share of current fraud losses caught at a fixed review budget, and (b) good customers no longer wrongly blocked (false positives × order margin). Careem's case shows (b) is often the bigger, easier win.
- Vendor chargeback cuts of 80–99% often include a chargeback *guarantee*, where the vendor pays. They are not pure model performance. Do not copy them.
- Time to value: weeks, once there are labelled past cases. Shadow mode (as at Careem) is a good first month.

### Gaps
- No measured numbers found for insurance-claims fraud, delivery or courier fraud, or refund abuse (Talabat, Noon: nothing public found).
- No independent, third-party comparison of fraud vendors.

## 4. Lead scoring and conversion prediction (real estate, automotive, B2B, education)

### Takeaway
Rigorous evidence is thin. One older academic experiment roughly **doubled lead conversion (8% → 17%)** over 3 months. Most "3x" or "+67%" figures are blog claims that copy each other. A reasonable calculator default is a **10–30% relative lift** in conversion for the same sales effort, or the same conversions with less rep time.

### Cited Findings
- A literature review in *Information Technology and Management* (2023) cites Duncan & Elkan: a probabilistic lead-scoring model raised lead conversion from **8% to 17%** in a **3-month experiment**. A telecom case reached **15.73%** conversion against a typical ~10% baseline. [academic review, 2ND for the original experiment] — [Europe PMC PDF](https://europepmc.org/api/getPdf?pmcid=PMC9890437); [ResearchGate](https://www.researchgate.net/publication/367962051_The_state_of_lead_scoring_models_and_their_impact_on_sales_performance)
- An aggregator claims HubSpot found teams using predictive scoring closed **18% more deals** from the same inbound volume against a matched cohort. It also cites a "Gartner 67% median improvement". Neither could be verified. [2ND, unverified] — [Stealth Agents 2026](https://stealthagents.com/research/ai-lead-scoring-automation-statistics-2026); [Amra & Elma](https://www.amraandelma.com/predictive-lead-scoring-statistics/)

### Inferences
- In UAE real estate and automotive, where sales staff call many portal leads, the money case is **rep time**: call the top 30% of leads first. Value = hours saved × cost, plus extra deals × commission. A holdout (half the reps or leads get the scores) gives a measured result in 1–2 sales cycles.

### Gaps
- No measured real-estate, automotive or education-enrolment cases. No sources on rep time saved.

## 5. No-show prediction, dynamic pricing, credit and collections, CLV and next-best-offer, staff scheduling

### Takeaway
No-show prediction has the **best evidence of any use case here**: several randomised trials in clinics. Model-targeted reminders cut no-shows modestly (about 7% relative for an extra text; 36% → 33% for calls; a median risk ratio of 0.61 for targeted phone calls across 3 RCTs). Dynamic pricing in hotels: one peer-reviewed pilot shows **+11.8% RevPAR**; vendors claim 5–30%. Collections: one small-firm study and vendor numbers (DSO down 5–22 days). I found no usable evidence for CLV, next-best-offer or staff scheduling.

### Cited Findings
- **No-shows, Kaiser Permanente Washington (pragmatic RCT, 2022):** high-risk patients (flagged by a model) got one or two texts. The extra text cut primary-care no-shows by **7%** (RR 0.93, 95% CI 0.89–0.96). [RCT] — [PubMed 35609163](https://pubmed.ncbi.nlm.nih.gov/35609163/)
- **No-shows, safety-net primary care (randomised QI, *J Gen Intern Med* 2023):** model-driven live calls for at-risk patients cut no-shows from **36% to 33%** and narrowed racial and ethnic gaps. There were 2,858 patients in the intervention group and 2,982 in control. [RCT] — [Springer JGIM](https://link.springer.com/article/10.1007/s11606-023-08209-0)
- **No-shows, systematic review (*JAMIA* 2022/23):** across 3 RCTs, prediction-targeted phone reminders had a median no-show **RR of 0.61** (about 39% fewer no-shows among those targeted). Targeted texts were judged effective, but on one RCT. [systematic review of RCTs] — [JAMIA via Ovid](https://www.ovid.com/journals/jamia/fulltext/10.1093/jamia/ocac242~predictive-model-based-interventions-to-reduce-outpatient)
- **Hotel dynamic pricing:** a reinforcement-learning pricing pilot at **5 budget-chain hotels**, judged by **synthetic control**, gave **+11.8% RevPAR**. Occupancy (+5.15%) and ADR (+5.93%) were each not significant alone. It was reportedly published in the *Journal of Operations Management*; I did not open the paper. [QE, 2ND] — [Prostay blog](https://www.prostay.com/blog/hotel-dynamic-pricing-automation-2026/)
- Industry claims: hotels with revenue-management systems get **5–20% higher RevPAR** than manual-pricing peers (STR data, as cited). Independent hotels get **10–15% within 6–12 months** (Duetto and RoomMaster guides, as cited). [2ND/VENDOR] — [Letaido](https://www.letaido.it/ai-hotels-revenue-management-roi-2026); [RevEvolve](https://revevolve.ai/blog/hotel-revenue-management-software)
- **Collections, DK Company (a Chinese SME manufacturer, action research):** AI risk segmentation and payment-behaviour prediction brought DSO to **52 days**, bad-debt rate to **6.2%**, and the 30-day recovery rate to **88%**. The baseline is not in the snippet. [academic action research, single case] — [HRMARS PDF](https://hrmars.com/papers_submitted/27477/ai-driven-optimization-of-debt-collection-efficiency-in-accounts-receivable-an-action-research-case-study-of-dk-company.pdf)
- Collections vendors: Yaskawa America cut DSO by **5.5 days** with AI prioritisation (HighRadius). An unnamed tech firm went from **78 to 56 days** DSO (Tesorio). Hackett is cited for **10–15 days** less DSO within 18 months. [VENDOR/2ND] — [HighRadius](https://www.highradius.com/resources/Blog/how-agentic-ai-is-making-debt-collection-smarter-and-more-efficient/); [Tesorio](https://www.tesorio.com/blog/effective-collection-management-software-to-boost-recovery-rates); [Stealth Agents](https://stealthagents.com/research/ai-collections-automation-statistics-2026)
- **Emirates NBD (GCC) collections trial:** 4,000 accounts split equally between AI and staff. AI showed a **15% productivity improvement**. [2ND, blog citing press] — [Purple Rocket](https://purplerocket.co/news/emirates-nbd-ai-lessons-uae-smes/)

### Inferences
- No-shows suit UAE clinics, salons and restaurants well. The value equals no-shows avoided × average visit revenue. Use about **5–15% relative reduction** for texts and up to about **30–40% among the called high-risk group** for calls. The trials are US healthcare, so check local behaviour with a holdout.
- B2B receivables: DSO days saved × daily sales × cost of capital, plus bad debt avoided. Use 5–15 days as the range, from the low end of vendor claims.
- Hotels: use +5–12% RevPAR for an independent hotel moving off manual pricing. Note that DCLab would be competing with established RMS vendors.

### Gaps
- No sources found for BNPL credit models, CLV or next-best-offer uplift, or staff scheduling (labour cost saved). These need a separate search.

## 6. Evidence quality: randomised or holdout results vs vendor claims; time to value

### Takeaway
Randomised or controlled evidence exists for: churn campaigns (telecom, insurance), no-show reminders (healthcare), and hotel pricing (synthetic control, one pilot). Nearly everything else (fraud, forecasting, collections, lead scoring, food waste) is vendor-reported or consulting aggregates. The controlled studies show **smaller** effects than vendor claims, and sometimes **negative** ones.

### Cited Findings
- A retention campaign randomised over 65,000 customers *raised* churn from about 6% to 10%. [RCT] — [Columbia](https://business.columbia.edu/faculty/research/perils-proactive-churn-prevention-using-plan-recommendations-evidence-field)
- No-show RCTs: effects of RR 0.93 (texts) to 0.61 (targeted calls). [RCT] — [PubMed](https://pubmed.ncbi.nlm.nih.gov/35609163/); [JAMIA](https://www.ovid.com/journals/jamia/fulltext/10.1093/jamia/ocac242~predictive-model-based-interventions-to-reduce-outpatient)
- Hotel pricing synthetic-control pilot: +11.8% RevPAR, against vendor claims of 15–30%. — [Prostay](https://www.prostay.com/blog/hotel-dynamic-pricing-automation-2026/)
- Vendor figures are self-reported, with varied baselines and periods. — [Riskified/Sift/Forter pages above](https://sift.com/platform/payment-protection/)
- Time-to-value signals: Winnow reports −42% in the **first 6 months** ([Impact report](https://650776.fs1.hubspotusercontent-na1.net/hubfs/650776/2025/Winnow%202024-25%20Impact%20Report.pdf?hsCtaAttrib=191294302227)). InterContinental Fujairah was >50% in **6 months** ([Hotel Dive](https://www.hoteldive.com/news/ai-assisted-kitchen-solution-to-reduce-food-waste/649553/)). Hotel RMS gives 10–15% in **6–12 months** ([RevEvolve](https://revevolve.ai/blog/hotel-revenue-management-software)). No-show trials measure over weeks to months ([PubMed](https://pubmed.ncbi.nlm.nih.gov/35609163/)). Collections DSO improves over about **18 months** (Hackett, 2ND) ([Stealth Agents](https://stealthagents.com/research/ai-collections-automation-statistics-2026)).

### Inferences
- For a client calculator, apply a **"vendor discount"**: take one-third to one-half of vendor-claimed uplift as the planning number. Then replace it with the client's own holdout measurement after the first cycle. This is a judgment, not a sourced rule.
- Rough time to first measured value: fraud and no-shows in 1–2 months; churn in 1 renewal cycle (1–3 months); forecasting and inventory in 2–6 months; pricing and collections in 6–12 months.

### Gaps
- I found no meta-study that compares vendor-claimed against independently measured ML uplift across use cases.

## 7. GCC / Middle East case studies with numbers

### Takeaway
Public, numeric GCC evidence is scarce. The usable items are: **Careem** (60% precision gain in fraud holds, 2024), **Emirates NBD** (15% productivity in an AI collections trial), and **Winnow in GCC hotels** (Hilton Dubai/Riyadh −61%, Emaar −72% and about US$350k, InterContinental Fujairah >50%). **Majid Al Futtaim** has only targets. Nothing numeric was found for Noon, Talabat, e&, STC, Americana, Al-Futtaim or Chalhoub.

### Cited Findings
- Careem: ML temporary holds gave **+60% precision** at recall ≥0.9; Jan 2024; shadow mode then gradual rollout. — [Careem Engineering](https://engineering.careem.com/posts/temporary-holds-leveraging-machine-learning-models-to-reduce-fraud-while-improving-customer-experience)
- Careem: graph-based fake-account blocking before fraud (2021; no figure). — [AWS](https://d1.awsstatic.com/onedam/marketing-channels/website/aws/en_US/product-categories/databases/case-studies/software-internet/careem-neptune-fraud%20detection-case-study.pdf)
- Emirates NBD: AI in a collections trial on 4,000 accounts gave **+15% productivity**. The bank reports 50+ AI use cases, including fraud. [2ND] — [Purple Rocket](https://purplerocket.co/news/emirates-nbd-ai-lessons-uae-smes/)
- Hilton MEA (Dubai, Riyadh): **−61%** food waste in 2023, then **−21%** more in 2024. Emaar Hospitality: **−72%, about US$350k**. InterContinental Fujairah: **>50% in 6 months**. [VENDOR] — [Winnow Hilton PDF](https://www.winnowsolutions.com/hubfs/2024/Case%20Studies/Hilton%E2%80%99s%20Green%20Ramadan%20Case%20Study%20%20(1).pdf?hsLang=en); [Hotel Dive](https://www.hoteldive.com/news/ai-assisted-kitchen-solution-to-reduce-food-waste/649553/)
- Majid Al Futtaim: a **target** of −30% carbon and food waste by 2027 (not a result). Carrefour UAE diverted 200+ tonnes with ReFarm in 2026 (diversion, not prediction). — [GoDubai](https://www.godubai.com/1/178558/LatestPR.asp); [Utilities ME](https://www.utilities-me.com/news/carrefour-repurposes-food-waste)

### Inferences
- The GCC F&B and hotel food-waste numbers are the most locally persuasive for DCLab's target clients, such as restaurant groups and hotels. They are vendor numbers and partly driven by measurement, so present them as "what peers report", not as DCLab's promise.
- Careem's fraud case is a good local example of the false-positive argument.

### Gaps
- No public numeric results found for Noon, Talabat, e&/Etisalat, STC, Americana, Al-Futtaim or Chalhoub. Their annual reports or conference talks (e.g., GITEX, AWS Summit Dubai) may hold some. These need targeted, one-company-at-a-time searches.
