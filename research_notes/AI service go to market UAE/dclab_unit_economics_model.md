# DCLab unit economics model (assumptions, not measurements)

Written by the coordinator from the founder's inputs ($200K, 12 months, 60/40 split) and the price ideas discussed in chat. Every number below is an ASSUMPTION to be replaced by real data from the first pilots. 1 USD = 3.6725 AED.

## Assumptions

- fund: 200000
- months: 12
- build_share: 0.6
- price_aed: 3500
- pilot_aed: 10000
- pilot_conv: 0.5
- churn: 0.03
- compute_usd: 50
- hour_usd: 50
- hours_new: 20
- hours_steady: 8
- founder_hours: 160
- delivery_share: 0.5
- average monthly price: AED 3500 = $953; pilot: AED 10000 = $2,723

## Gross margin per client depends on hours

| Delivery hours / client / month | Labour cost ($50/h) | Compute | Total cost | Gross margin |
|---|---|---|---|---|
| 4 | $200 | $50 | $250 | 74% |
| 8 | $400 | $50 | $450 | 53% |
| 12 | $600 | $50 | $650 | 32% |
| 20 | $1,000 | $50 | $1,050 | -10% |
| 30 | $1,500 | $50 | $1,550 | -63% |

Reading: at about 8 hours a month the service earns a ~53% gross margin (agency-like); at 4 hours ~74% (close to software); at 20 hours it loses money.

## Solo founder capacity (80 delivery hours a month)

- 4 h per client → at most 20 clients
- 8 h per client → at most 10 clients
- 20 h per client → at most 4 clients

## Pipeline math (cold outbound, typical assumed rates)

To end with 15 paying clients: 30 pilots ← 120 discovery calls (25% become pilots) ← 240 replies (50% book a call) ← 4,800 cold messages (5% reply). Over 10 months that is ~480 messages a month (~112 a week). Warm introductions need far fewer contacts.

## 12-month scenario

Pilots: none in months 1–2 (build), 2 a month in months 3–5, 3 a month in months 6–12; half convert to the monthly service the month after the pilot; 3% of clients leave each month. Spend is flat: $200K / 12 = $16,667 a month.

| Month | New pilots | Clients | MRR ($) | Pilot revenue ($) | Total revenue ($) | Cash left ($) |
|---|---|---|---|---|---|---|
| 1 | 0 | 0.0 | 0 | 0 | 0 | 183,333 |
| 2 | 0 | 0.0 | 0 | 0 | 0 | 166,667 |
| 3 | 2 | 0.0 | 0 | 5,446 | 5,446 | 155,446 |
| 4 | 2 | 1.0 | 953 | 5,446 | 6,399 | 145,178 |
| 5 | 2 | 2.0 | 1,877 | 5,446 | 7,323 | 135,835 |
| 6 | 3 | 2.9 | 2,774 | 8,169 | 10,943 | 130,111 |
| 7 | 3 | 4.3 | 4,120 | 8,169 | 12,289 | 125,734 |
| 8 | 3 | 5.7 | 5,426 | 8,169 | 13,595 | 122,662 |
| 9 | 3 | 7.0 | 6,693 | 8,169 | 14,862 | 120,858 |
| 10 | 3 | 8.3 | 7,922 | 8,169 | 16,091 | 120,282 |
| 11 | 3 | 9.6 | 9,114 | 8,169 | 17,283 | 120,898 |
| 12 | 3 | 10.8 | 10,270 | 8,169 | 18,439 | 122,670 |

End of month 12: about 11 paying clients, MRR ≈ $10,270 (≈ AED 37,716), ARR ≈ $123,239; revenue in the year ≈ $122,670; cash left ≈ $122,670.

Break-even needs MRR ≈ $16,667 a month → about 17 clients at $953/month (if spend stays at today's level).

## LTV and CAC (illustrative)

- Average client life at 3% monthly churn ≈ 33 months; at 8 h/month gross margin ≈ 53%; LTV (gross profit) ≈ $16,768.
- If the $80K marketing-and-pilots budget yields ~11 clients, blended CAC ≈ $7,273; LTV:CAC ≈ 2.3 (target ≥ 3); CAC payback ≈ 14 months of gross profit.

## Time check (the hidden limit)

Assume each 3-week pilot takes about 40 founder hours (data cleaning, model, explaining results). In month 12 the scenario has 3 pilots (≈120 h) plus ~11 clients at 8 h (≈88 h) = ≈208 delivery hours, while one founder has ≈160 working hours in total and also needs time to sell (the pipeline above needs ~12 discovery calls a month plus outreach). So the scenario is NOT possible for one person unless: (a) pilot hours fall to ~15 by month 6 through automation (the AI agents doing the data preparation), (b) client hours fall to ~4, or (c) a delivery helper is hired. Hours per pilot and per client are therefore the most important numbers to measure from the first customer on.

Also note: the cash in this scenario does not include the first-year cash needs that differ from a flat spend (for example the $120K build budget may be spent early), payment delays of 30–90 days common in the UAE, or 5% VAT (collected and passed on, not revenue).
