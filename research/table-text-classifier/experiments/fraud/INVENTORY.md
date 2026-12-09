# Fraud data inventory for a fraud-specialised table classifier

Written 2026-12-08, read-only scan of `data/downloads/tables/{kaggle,openml,hf,uci}/` and `data/downloads/credit_card_fraud/`.
No download, no model call. Numbers (rows, columns, positive rate) were computed from the files on this Mac.
"Used by us" was checked against `training_records/training_bundle/round1/runs/table_text/stage2/split.json`
(train / unseen / test_tables / k1000_tables), `.../stage2/exp/tables.json` (selection, dev),
`.../stage2/exp/sprint_data/extra_audit.csv` (the 252 audited "extra" tables; keep=True means they are in every
set built with `extra`, e.g. `more`, `ep_h2`, `ep_p2`, `big1_hint`, `big1_plain`) and `.../stage2/exp/data_audit.csv`.

## Summary

- **About 90 fraud-like tables were looked at; they collapse into ~45 source families.** Only ~25 families are
  real financial/insurance/payment fraud tables with a usable yes/no target. Most of them (about 20) are **synthetic**
  (generators, LLM-made, or "realistic synthetic" uploads).
- **Real + named (meaningful) columns + licence that allows commercial use, core fraud (money, cards, claims):
  at most 3 families, and none is clean.** Angoss vehicle-insurance claims (real, CC0 as stored, upstream licence
  unclear), Medicare provider fraud (labels of unclear origin), China recruitment fraud (real job ads, labels made
  by rules). The famous real one, ULB credit card, has only PCA columns (V1..V28).
- **Adjacent real families (phishing, fake accounts, job scams): about 7**, most with CC BY / CC0 licences.
- **No fraud table is in our sealed test set (31 test tables) or in selection/dev.** One fake-claim table
  (LIAR political fact-checks, not fraud) is in the 111 "unseen" tables.
- **Important: today's general model has already trained on fraud.** 19 fraud-like tables are in stage 2's
  `train` split and 7 more in the kept "extra" tables (used by `big1_*`). So arm A is not "fraud-free"; held-out
  fraud test families must be chosen among the families that are still unused (list in the verdict).

Licence column: the licence **as stored in meta.json** (the uploader's choice). Commercial = yes (CC0, CC BY,
CC BY-SA, ODbL, PDDL, ODC-By, MIT, Apache), no (any NC), unclear (GPL/LGPL/AGPL applied to data, OpenML "Public",
or a re-upload whose upstream owner set different terms). A re-uploader cannot grant more than the upstream owner,
so "yes (as stored)" is not a legal clearance.

Use codes: **TRAIN** = stage-2 train split; **EXTRA-kept** = audited extra table kept (in `more`/`ep_h2`/`big1_*`
sets); **EXTRA-dropped** = audited but not kept; **UNSEEN** = stage-2 unseen evaluation table; **TEST** = sealed test;
**unused** = in none of these.

---

## 1. Core fraud families (payments, cards, banking, insurance, healthcare claims, loans)

### F1. ULB credit card fraud (Worldline + ULB MLG, Sept 2013, European cardholders) — REAL, PCA columns

| id | source | licence (stored) | comm. | rows | cols | target | pos. rate | used |
|---|---|---|---|---|---|---|---|---|
| kaggle/isaikumar__creditcardfraud | Kaggle re-upload ("Original Version" link to mlg-ulb) | CC0-1.0 | unclear (upstream is ODbL/DbCL) | 284,807 | 31 | Class | 0.173 % | unused |
| kaggle/rehanliaqat17__creidct-card | Kaggle re-upload | PDDL | unclear (upstream) | 284,807 | 31 | Class | 0.173 % | unused |
| kaggle/whenamancodes__fraud-detection | Kaggle re-upload | ODbL-1.0 | yes (share-alike) | 284,807 | 31 | Class | 0.173 % | unused |
| kaggle/divyaraj2006__credit-card-fraud-detection | Kaggle, first 999 rows | CC0-1.0 | unclear | 999 | 31 | Class | 0.2 % (2 rows) | TRAIN |
| openml/1597 creditcard | OpenML | "Public" | unclear | 284,807 | 31 | Class | 0.173 % | TRAIN |
| openml/4154 CreditCardSubset | OpenML subset | "Public" | unclear | 14,240 | 31 | Class | 0.162 % | TRAIN |
| openml/46455 Credit_Card_Fraud_Classification | OpenML 10 % sample | CC BY 4.0 | yes (as stored) | 28,480 | 31 | class | 0.172 % | TRAIN |
| openml/46568 Credit_Card_Fraud | OpenML 10 % sample (same as 46455) | CC BY 4.0 | yes (as stored) | 28,480 | 31 | class | 0.172 % | unused |
| data/downloads/credit_card_fraud/creditcard.csv | local copy, no meta.json | none stored | unclear | 284,807 | 31 | Class | 0.173 % | (not in stage 2) |

Real (published by ULB; described as real transactions). Columns: Time (seconds since first row), V1..V28 (PCA),
Amount. No free text, no entity ids, no history features possible. **Not meaningful for a text-reading model**
("V14: 0.3" carries no words). Already in TRAIN through 4 copies.

### F2. Sparkov simulated card transactions (kartik2112, Brandon Harris's Sparkov generator) — SYNTHETIC

| id | source | licence | comm. | rows | cols | target | pos. rate | used |
|---|---|---|---|---|---|---|---|---|
| kaggle/kartik2112__fraud-detection | Kaggle original (only fraudTest.csv here; fraudTrain.csv not downloaded) | CC0-1.0 | yes | 555,719 | 23 | is_fraud | 0.386 % | unused |
| kaggle/dermisfit__fraud-transactions-dataset | byte-identical copy (same SHA-256) | CC0-1.0 | yes | 555,719 | 23 | is_fraud | 0.386 % | TRAIN |
| kaggle/chetanmittal033__credit-card-fraud-data | same rows, index column renamed | CC0-1.0 | yes | 555,719 | 23 | is_fraud | 0.386 % | TRAIN |
| kaggle/dhruvb2028__credit-card-fraud-dataset | western-US subset of train+test (30 % of trans_num in fraudTest, dates 2019-2020) | CC0-1.0 | yes | 339,607 | 15 | is_fraud | 0.525 % | TRAIN |
| openml/46504 Is_fraud | OpenML; 96 % of cc_num in fraudTest; label looks inverted (99.7 % "1") | CC BY 4.0 | yes (as stored) | 5,227 | 21 | is_fraud | 99.7 % "1" (suspect) | TRAIN |

Synthetic: the description says it was generated with Sparkov and the faker library. Named columns (merchant,
category, amt, city, job, dob), a time column, card id (cc_num) so history features are possible, fake names and
addresses. In TRAIN through 4 copies.

### F3. PaySim mobile-money simulator (Lopez-Rojas et al.) — SYNTHETIC (simulated from real logs)

| id | source | licence | comm. | rows | cols | target | pos. rate | used |
|---|---|---|---|---|---|---|---|---|
| kaggle/gopalmahadevan__fraud-detection-example | Kaggle sample of PaySim | CC-BY-SA-4.0 | yes (share-alike) | 101,613 | 11 | isFraud | 0.114 % | TRAIN |
| hf/CiferAI__cifer-fraud-detection-mini-dataset | 20-row PaySim sample | apache-2.0 | yes | 20 | 11 | isFraud | (0 or 1 rows) | unused, too small |

Columns: step (hour), type, amount, nameOrig/nameDest (account ids), balances. Time and entity ids present.
Known leak: balance columns nearly reveal the label.

### F4. IEEE-CIS (Vesta) — REAL but UNUSABLE here

| id | what it is | licence | used |
|---|---|---|---|
| kaggle/hexinzhu2025__credit-card-fraud-dataset | IEEE-CIS **test** file, 177,162 x 432, **no isFraud column** | ODbL as stored; upstream is Kaggle competition rules | unused |
| kaggle/muhakabartay__yourallmodelsdata | model **predictions** (submissions), TransactionID + predicted isFraud | CC0 as stored | unused |

No labels in either. The competition licence restricts use; do not rely on the re-uploader's licence.

### F5. ULB look-alike, 1000 rows x 8 (Time, V1..V5, Amount, Class) — SYNTHETIC

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/aliiihussain__credit-card-fraud-detection | CC BY 4.0 | yes | 1,000 | 8 | Class | 1.8 % | TRAIN (audit: unlearnable) |
| kaggle/ranafayezz__credit-card-fraud | CC0-1.0 | yes | 1,000 | 8 | Class | 1.8 % | unused — byte-identical to the above |

### F6. Angoss "carclaims" vehicle insurance fraud (1994-1996) — REAL (used in Phua et al. 2004 and many papers)

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/shivamb__vehicle-claim-fraud-detection (fraud_oracle.csv) | CC0-1.0 | yes as stored; upstream (Angoss KnowledgeSeeker sample) unclear | 15,420 | 33 | FraudFound_P | 5.99 % | unused |
| kaggle/khusheekapoor__vehicle-insurance-fraud-detection (carclaims.csv) | CC0-1.0 | same | 15,420 | 33 | FraudFound | 5.99 % | **EXTRA-kept** |

Same rows (PolicyNumber sets identical). Named, meaningful columns (Make, AccidentArea, Fault, PolicyType,
VehiclePrice, PoliceReportFiled, WitnessPresent, AgentType, AddressChange-Claim...). Month/week/year columns (coarse
time), PolicyNumber and RepNumber ids (rep history possible), no free text. **The best real, meaningful fraud table
we have; but it is already in the extra training tables.**

### F7. "insurance_claims.csv" auto claims, fraud_reported (widely re-uploaded; origin not stated) — PROBABLY SYNTHETIC

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/mexwell__insurance-claims | CC BY 4.0 | yes as stored; upstream unknown | 1,000 | 40 | fraud_reported (Y/N) | 24.7 % | unused |

Description claims "sourced from various insurance providers", but signs of synthesis: incident dates only
2015-01-01..2015-03-01, an empty `_c39` column, and `insured_hobbies` = chess -> 83 % fraud, cross-fit -> 74 %
(an implausible planted signal). Named columns, dates, policy_number; no real entity history.

### F8. Medicare provider fraud (rohitrox) — REAL-LOOKING, label origin UNCLEAR

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/rohitrox__healthcare-provider-fraud-detection-analysis | CC0-1.0 | yes as stored; upstream unclear | 5,410 providers (label table); 558k claims, 139k beneficiaries | 2 + 25-30 | PotentialFraud (Yes/No) per provider | 9.35 % | unused |

Multi-table: the label is per provider, the features must be aggregated from inpatient/outpatient claims and
beneficiaries (claim dates, diagnosis/procedure codes, physician ids). Many believe the claims come from CMS's
synthetic public-use files and that the fraud label was attached by the uploader; I could not confirm either
way. Test files have no labels.

### F9. China recruitment fraud (51job, Boss Zhipin, Liepin) — REAL data, RULE-MADE labels

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/lplsdemon__china-recruitment-fraud-dataset | ODbL-1.0 | yes (share-alike) | 251,381 | 8 | scam_probability (0..80 in steps of 10) | not binary; e.g. >= 30 gives ~22 % | unused |

Job ads (Chinese text: job name, company, salary, address). The description says the probability comes from "a
simple set of statistical rules", so a model can at best re-learn the rules. Weak test of fraud skill.

### F10. EMSCAD fake job postings (University of the Aegean) — REAL, text-heavy

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/subhajournal__job-fraud-detection | AGPL-3.0 (as stored) | unclear (copyleft on data; upstream terms not stored) | 17,880 | 16 | Fraudulent | 4.84 % | **EXTRA-kept** |

Long free-text columns (description, requirements, benefits). No time, no entity ids.

### F11. "card_transdata" (dhanushnarayananr, "sourced by some unnamed institute") — PROBABLY SYNTHETIC

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/dhanushnarayananr__credit-card-fraud | CC0-1.0 | yes as stored | 1,000,000 | 8 | fraud | 8.74 % | unused |

7 engineered features (distance_from_home, ratio_to_median_purchase_price, used_chip, used_pin_number,
online_order...). Origin not stated; models reach near-perfect scores on it, a common sign of a generated table.

### F12. "Credit card fraud 2026" (20,000 x 26, named columns, is_ai_generated_scam_attempt) — SYNTHETIC

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/srisyra02__credit-card-fraud-and-transaction-risk | CC0-1.0 | yes | 20,000 | 26 | is_fraud | 1.70 % | TRAIN |
| kaggle/uditjain13__credit-card-fraud-detection-2026 | CC0-1.0 | yes | 20,000 | 26 | is_fraud | 1.70 % | unused — same schema and identical rates (different file hash); treat as the same family |

### F13. Open Metaverse blockchain transactions — SYNTHETIC (stated "realistic"; no real chain source)

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/faizaniftikharjanjua__metaverse-financial-transactions-dataset | CC BY 4.0 | yes | 78,600 | 14 | anomaly (low/moderate/high_risk) | high_risk 8.3 % | unused |
| openml/46361 Risk_Level_Classification | CC BY 4.0 | yes | 78,600 | 19 (one-hot) | anomaly | — | TRAIN (audit: shortcut) |

Label is almost a function of risk_score (shortcut).

### F14. Single-upload synthetic fraud tables (one family each)

All say "synthetic", "simulated", "realistic synthetic" or "fictional" in their description unless noted.

| id | licence | comm. | rows | cols | target | pos. | time / ids / text | used |
|---|---|---|---|---|---|---|---|---|
| kaggle/abhaypanchal__credit-fraud | CC0 | yes | 32,300 | 10 | is_fraud | 48.2 % (implausible) | no / no / no | TRAIN |
| kaggle/englishtalks__bank-fraud-detection-for-upi-payments (file `upi_fraud_synthetic.csv`) | GPL-3.0 | unclear | 2,000 | 23 | is_fraud | 4.4 % | yes / payer, payee, device / no | TRAIN (shortcut) |
| kaggle/jatinkhandelwal112__indian-financial-fraud-dataset (4 tables) | CC0 | yes | 250,000 tx | 20 (+customers, cards, merchants) | Fraud_Flag | 5.39 % | yes / customer, card, merchant / Fraud_Reason leaks the label | unused |
| kaggle/jayjoshi37__digital-payment-fraud-detection | CC0 | yes | 7,500 | 15 | fraud_label | 6.52 % | hour / user_id / no | EXTRA-dropped |
| kaggle/mohankrishnathalla__credit-card-fraud-detection-dataset-2026 | CC0 | yes | 100,000 | 43 | is_fraud | 2.06 % | yes / customer, card, merchant / fraud_type and fraud_amount_lost leak | EXTRA-dropped |
| kaggle/nafiulislam490__bank-transaction-fraud-detection-dataset | CC0 | yes | 1,000,000 | 26 | is_fraud | 5.53 % | yes / customer_id / fraud_type leaks | TRAIN (shortcut) |
| kaggle/nudratabbas__healthcare-fraud-detection-dataset | CC0 | yes | 10,000 | 20 | Is_Fraud | 8.29 % | claim date / provider, claim / no | TRAIN |
| kaggle/prajwaldongre__loan-application-and-transaction-fraud-detection (2 tables) | CC0 | yes | 50,000 + 50,000 | 21 / 16 | fraud_flag | 2.05 % / 1.00 % | yes / customer_id / transaction_notes text | TRAIN (but the task used was **loan_status**, not fraud) |
| kaggle/pratyushpuri__payment-card-fraud-detection-with-ml-models-2025 | CC0 | yes | 2,133 | 16 | Fraud_Flag | 3.09 % | yes / customer, store / no | unused |
| kaggle/ravalsmit__fraudulent-claims-detection-dataset | CC0 | yes | 10,000 | 10 | Fraudulent_Claim | 5.0 % (exact) | no / no / no | unused |
| kaggle/rohit8527kmr7518__digital-payment-fraud-detection-benchmark (train + test) | CC0 | yes | 300,113 + 99,887 | 21 | is_fraud | 1.62 % / 1.99 % | yes (time split) / customer, merchant / post_auth_risk_score leaks | TRAIN (shortcut) |
| kaggle/samayashar__fraud-detection-transactions-dataset | CC0 | yes | 50,000 | 21 | Fraud_Label | 32.1 % | yes / user_id / no | EXTRA-kept |
| kaggle/tejalaveti2306__health-insurance-claims-data-for-fraud-detection | CC0 | yes | 20,100 | 30 | Is_Fraudulent | 24.9 % | yes / patient, hospital, policy / no | EXTRA-kept |
| kaggle/umuttuygurr__e-commerce-fraud-detection-dataset | CC0 | yes | 299,695 | 17 | is_fraud | 2.21 % | yes / user_id / no | TRAIN |
| kaggle/waddahali__fraud-detection | CC-BY-NC-SA-4.0 | **no** | 7,000 | 13 | is_fraud | 10.3 % | hour / no / no | TRAIN (unlearnable) — NC licence in training |
| kaggle/goyaladi__fraud-detection-dataset (10 small tables, 1,000 rows each) | CC0 | yes | 1,000 | 2-4 per table | FraudIndicator | 4.5 % | yes / customer, merchant / no; looks randomly generated | unused |
| kaggle/tekhnikalab__fintech-fraud-detection-dataset | ODC-By | yes | 1,250 | 8 | ground_truth_label (pass/fail/needs_review) | 3 classes | — | EXTRA-dropped |
| kaggle/danielprezhernndez__fraudulent-european-roulette-dataset | ODbL | yes | 525,600 | 15 | fraud_technique (0 or technique id) | 4.9 % non-zero | yes / no / no — casino cheating, generated | unused |

### F15. Anonymised tables of unknown origin

| id | licence | comm. | rows | cols | target | pos. | used |
|---|---|---|---|---|---|---|---|
| kaggle/volodymyrgavrysh__fraud-detection-bank-dataset-20k-records-binary | CC0 | yes as stored; origin unknown | 20,468 | 114 (col_0..col_111) | targets | 26.6 % | unused |
| kaggle/smohapat__detect-fraudulent-transactions | ODbL | yes as stored; looks like a hackathon file, origin unknown | 348,978 | 51 (num_var_*, cat_var_*) | target | 10.7 % | EXTRA-kept |
| kaggle/younusmohamed__payment-fraud-empowering-financial-security | CC-BY-NC-SA-4.0 | **no** | 39,221 | 8 | label | 1.43 % | TRAIN (shortcut) — NC licence in training |

Real or synthetic: unknown. The first two have no meaningful column names.

### F16. Not fraud, or no fraud label (named "fraud"/"claim" but should not count)

| id | why it does not count | used |
|---|---|---|
| kaggle/subhajournal__credit-card-fraud-dataset | It is the **German credit** table (Weka `credit_fruad.arff`, 1,000 x 21, good/bad 70/30): credit risk, not fraud; a copy of the credit-g family | TRAIN |
| openml/46358, openml/46359 Fraud-Detection-Updated | Micro-loan default (dpd counts, bad_flag 10 %): credit default, not fraud | 46358 TRAIN, 46359 unused |
| kaggle/arashnic__fake-claim-dataset | LIAR political fact-check statements ("fake claim" = false statement) | **UNSEEN** (stage-2 evaluation) |
| kaggle/hawkingcr__airbnb-for-boston-with-fraud-detection | Real Airbnb Boston listings, but the "fraud" label (21 %) was added by the uploader with no method stated; AGPL | TRAIN |
| kaggle/mastmustu__insurance-claims-fraud-data | No fraud label (CLAIM_STATUS A/D is approval); also contains fake SSN/routing numbers | unused |
| kaggle/ravalsmit__insurance-claims-and-policy-data, kaggle/leandrenash__enhanced-health-insurance-claims-dataset, kaggle/generaterealdata__synthetic-auto-insurance-claims, kaggle/franciscogarate__fictitious-cases-of-insurance-claims | Claims without a fraud label (status, amount) | generaterealdata TRAIN (task status), leandrenash EXTRA-dropped, others unused |
| kaggle/shubhankartiwari__fraud-narrative-audit-embedding-metadata-rouge | 30-100 rows of LLM narrative audits | unused |
| kaggle/goyaladi/... SuspiciousFlag, kaggle/nickkrikota__synthetic-customer-data, hf/coan__bot_etherium | no fraud target / not fraud | unused |
| simple "insurance" tables (caom838, pankeshpatel, parthasdey2304, raghupalem, simranjain17, rupakroy) | premiums/charges, not fraud | unused |

## 2. Adjacent families (deception, not money fraud)

| family | ids | real? | licence (stored) | comm. | rows x cols | target, pos. | used |
|---|---|---|---|---|---|---|---|
| P1 UCI Phishing Websites (Mohammad, Thabtah, McCluskey) | openml/46948; openml/44673..44677 (2,000-row samples); kaggle/shibumohapatra__book-my-show | real sites, engineered -1/0/1 features | CC BY 4.0 (OpenML 46948), "Public" (44673-7), LGPL (Kaggle) | yes for 46948 | 11,055 x 31 | PhishingWebsite ~44 % | 46948, 44673, book-my-show TRAIN |
| P2 UCI Website Phishing (1,353 rows) | kaggle/ahmednour__website-phishing-data-set; openml/46963 | real | GPL-2.0 / CC BY 4.0 | yes (OpenML copy) | 1,353 x 10 | 3 classes | both TRAIN |
| P3 Phishing_Legitimate_full (Tan, Mendeley) | openml/46868 | real URLs | CC BY 4.0 | yes | 10,000 x 49 | CLASS_LABEL 50 % | EXTRA-kept |
| P4 Web page phishing (Hannousse & Yahiouche, Mendeley) | hf/pirocheto__phishing-url | real URLs | CC BY 4.0 | yes | 11,430 x 89 (train + test) | status 50 % | EXTRA-kept |
| P5 PhiUSIIL + LegitPhish URLs | kaggle/saifeldenismail__pulldd-phishing-url-low-latency-detection-dataset | real URLs | LGPL-3.0 as stored (PhiUSIIL on UCI is, I believe, CC BY 4.0: not verified) | unclear | 299,306 x 33 | label 54.8 % | TRAIN |
| P6 Phishing / fraud e-mails | kaggle/naserabdullahalam__phishing-email-dataset (Nigerian_Fraud, Nazario, SpamAssassin, Ling...); kaggle/subhajournal__phishingemails | real e-mails, free text | CC-BY-SA-4.0 / LGPL-3.0 | yes / unclear | 1.5k-18.6k each | label 16-40 % | unused |
| A1 Instagram fake/spammer accounts | kaggle/free4ever1__instagram-fake-spammer-genuine-accounts (696 rows, hand-labelled); hf/nahiar__instagram_bot_detection (5,000 rows, same schema, origin of the extra rows unknown) | real (Kaggle), unknown (HF) | CC BY 3.0 / MIT | yes | 696 x 12 / 5,000 x 12 | fake 50 % | unused |
| A2 Fake Twitter followers (MIB / Cresci 2015, fake users only) | hf/nahiar__fake_profile_social_media | real | MIT as stored (upstream academic) | unclear | 3,351 x 38, **one class** | none | unused, unusable alone |
| A3 Counterfeit banknotes (UCI) | openml/1462 banknote-authentication | real (wavelet features V1..V4) | "Public" | unclear | 1,372 x 5 | 44.5 % | TRAIN |
| A4 API access anomaly | kaggle/tangodelta__api-access-behaviour-anomaly-dataset | unknown | GPL-2.0 | unclear | 1,699 x 12 | outlier 34.9 % | unused |

## 3. Well-known public fraud datasets we do NOT have (not downloaded; from memory)

Licences are given only where I am fairly confident; "unknown" otherwise. Verify each before use.

| dataset | real / synthetic | columns | licence |
|---|---|---|---|
| Sparkov `fraudTrain.csv` (kartik2112, 1.30 M rows) — we only have fraudTest | synthetic | named | CC0 on Kaggle (same upload as F2) |
| PaySim full (ealaxi/paysim1, 6.36 M rows) | synthetic from real logs | named | CC BY-SA 4.0 (fairly confident) |
| BankSim (ealaxi/banksim1) | synthetic | named | unknown |
| IEEE-CIS Fraud Detection train set (Vesta) | real | partly masked (C1..C14, D1..D15, V1..V339) + some named | Kaggle competition rules (not an open licence; commercial use doubtful) |
| Bank Account Fraud (BAF) suite, Feedzai, NeurIPS 2022 (6 x 1 M rows, account opening) | synthetic (GAN-made from real data) | named | CC BY-NC-SA 4.0 (fairly confident) — **no commercial** |
| IBM Transactions for Anti-Money-Laundering (Altman et al., NeurIPS 2023) | synthetic (AMLworld) | named, account ids, time | unknown (I think CDLA-Sharing-1.0; not confident) |
| SAML-D synthetic AML (Oztas et al. 2023) | synthetic | named | unknown |
| Elliptic Bitcoin transactions (illicit / licit) | real | anonymised features (166) | unknown |
| Ethereum fraud / phishing accounts (several Kaggle uploads, XBlock) | real | named account aggregates | unknown |
| Credit Card Fraud Detection 2023 (nelgiriyewithana, 550k European) | unclear | V1..V28 anonymised | unknown |
| Fraud e-commerce (vbinh002, "Fraud_Data.csv" + IP-to-country) | unclear | named, user/device/ip, signup and purchase times | unknown |
| TalkingData AdTracking click fraud (Kaggle competition, 185 M rows) | real | named (ip, app, device, os, channel, click_time) | competition rules |
| EMSCAD original (University of the Aegean) / Kaggle shivamb "real or fake job posting" | real | text | unknown |
| US HHS-OIG LEIE exclusions + CMS Medicare Part B/D provider data (used by Bauder & Khoshgoftaar) | real | named, provider ids, years | US government public data (public domain, fairly confident); labels = exclusion list, not proven fraud |
| YelpChi / YelpNYC fake reviews; Amazon fraud users (graph benchmarks) | real | engineered/graph | unknown (academic use) |
| TwiBot-20/22 bot detection | real | profile + text | unknown |
| Amazon Fraud Dataset Benchmark (FDB, 2022) — a loader for ~9 sets (ieeecis, ccfraud, fraudecom, sparknov, twitterbot, malurl, fakejob, vehicleloan, ipblock) | mixed | mixed | per dataset; the FDB code is open, the data keeps each source's terms |
| Financial-statement fraud (AAER-based, Bao et al. 2020) | real | named accounting ratios | depends on Compustat (restricted) |

---

## 4. Verdict

### Counts

- Distinct fraud-like source families with a usable binary target: **about 30** (F1-F15 plus the 18 singles in F14,
  minus the unusable F4), of which **real: 6** (F1 ULB, F6 Angoss carclaims, F8 Medicare provider (doubtful),
  F9 China recruitment (rule labels), F10 EMSCAD, plus the doubtful F7), **synthetic: ~22**, **unknown: 3** (F15).
- **Real + meaningful named columns + commercially usable licence (as stored), core money/insurance fraud:**
  - F6 Angoss carclaims: real, meaningful, CC0 as stored; upstream terms not stated. **Best candidate.**
  - F8 Medicare provider: meaningful after aggregation, CC0 as stored; realness of the labels uncertain.
  - F9 China recruitment: real ads, ODbL; labels are rules, not confirmed fraud.
  - => **1 solid, 2 weak. Honest count: between 1 and 3; zero is "clean" on all three counts.**
  - F1 ULB is real and its licence works (ODbL) but fails "meaningful columns". F10 EMSCAD is real but its stored
    licence (AGPL) is unclear and it is mostly free text. F7 is likely synthetic.
- **Adjacent real families with usable licences:** P1, P2, P3, P4, P6 (e-mails, CC BY-SA copy), A1 (Instagram), and
  P5 if its upstream licence is confirmed: **6-7**.

### How many can be held out?

"Held out" must mean the whole family is absent from every training set of every arm (A, B and C). Today's
general model already saw F1, F2, F3, F5, F12, F13, the German-credit and micro-loan tables, P1, P2, P5, A3 and 11
synthetic singles (TRAIN), and, if it is a `big1_*`/`ep_h2`/`more` model, also F6 (carclaims), F10 (EMSCAD), P3,
P4, samayashar, tejalaveti and smohapat (EXTRA-kept).

Families still unused anywhere (candidate test families): F7 insurance_claims (1,000 rows, likely synthetic),
F8 Medicare provider (5,410 providers), F9 China recruitment (needs a threshold), F11 card_transdata (likely
synthetic), F15 volodymyrgavrysh (anonymised), and the singles jatinkhandelwal, pratyushpuri, ravalsmit,
goyaladi, mohankrishnathalla, jayjoshi (all synthetic); adjacent: P6 phishing e-mails, A1 Instagram fake accounts.

- Against today's model as it is: **at most 2-3 real-ish held-out fraud families (F8, F9, F7)**, none clean, plus
  ~6 synthetic ones. That is too few and too weak to call a fraud-specialist result.
- Cleaner design: **rebuild arm A without any fraud family** (A0), then hold out the real families
  F6 + F8 + F9 (+ F7) and 2-3 synthetic families of different generators (e.g. jatinkhandelwal, mohankrishnathalla,
  pratyushpuri), and train B/C on the remaining ~15 synthetic families plus F1 (ULB) and F2/F3. With 3 real + 3
  synthetic test families, results will have wide uncertainty: report per family, with intervals, never a single mean.

### Main risks

1. **Synthetic data.** Two thirds of the families are generators or "realistic synthetic" uploads. Their fraud
   signal is often one planted rule (chess hobby, risk_score, fraud_type columns). A fraud specialist trained on them
   may learn generator habits, not fraud. Score real and synthetic test families separately.
2. **Duplicates across uploads.** ULB has 9 copies (4 in TRAIN), Sparkov 5 (4 in TRAIN), carclaims 2, the 1000-row
   ULB look-alike 2 (byte-identical), the 2026 card table 2, metaverse 2, phishing websites 7. Split by family, not by
   file; check by schema + SHA-256 + row overlap (as done above for Sparkov, carclaims and ULB look-alike).
3. **Today's model already contains fraud.** Arm A is "general + some fraud", so A vs B understates the effect of
   adding fraud, and any family in A's training is not a fair test for A.
4. **Licences.** Two NC tables (waddahali, younusmohamed) are already in stage-2 TRAIN; GPL/LGPL/AGPL tables
   (englishtalks, hawkingcr, ahmednour, PULLDD, EMSCAD copy) are unclear for commercial use; many re-uploads relabel
   someone else's data as CC0. Licence as stored is the uploader's claim, not a clearance.
5. **Leaky columns.** fraud_type, Fraud_Reason, fraud_amount_lost, post_auth_risk_score, PaySim balances, risk_score
   reveal the label; they must be dropped before both training and testing, or the test measures leaks.
6. **Label quality.** openml/46504 has an inverted-looking label (99.7 % positives); China recruitment labels are
   rules; Medicare labels have no stated source; Airbnb "fraud" was invented by the uploader; prajwaldongre was used
   with loan_status, not fraud_flag.

### What I am unsure about

- Whether rohitrox's Medicare claims and labels are real (CMS) or synthetic plus an invented label.
- Whether mexwell's insurance_claims.csv is synthetic (strong signs, no proof).
- Whether dhanushnarayananr's card_transdata is synthetic (no source given; behaviour suggests so).
- The upstream licences of Angoss carclaims, EMSCAD, insurance_claims.csv, PhiUSIIL, and of the OpenML tables
  marked only "Public".
- Which exact model counts as "today's general model" (stage-2 champion trained without the extra tables, or a
  `big1_*` model trained with them); this decides whether carclaims (F6) and EMSCAD (F10) are still held-out options.
- uditjain13 vs srisyra02 have different file hashes; I treated them as one family from identical schema and rates
  without a row-by-row comparison.
