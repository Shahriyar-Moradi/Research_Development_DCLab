"""Cash model behind pitch deck v4 (2026-12-08): AED 10K average monthly fee, AED 15K paid pilot,
year-1 spend $200K ($16.7K/month), year-2 fixed $13K/month (founder + first hire + tools) + $50/client,
3% monthly churn. Pilots: none in months 1-3, 1/month in 4-6, 2/month in 7-12, then the scenario rate.
Result: break-even 7 clients at year-1 spend, 5 at year-2 costs; $200K back month 24 (slow: 1.5 pilots/mo,
30% convert) or month 17 (base: 2 pilots/mo, 50% convert). Estimates, not results."""
import math
AED = 3.6725
def run(pilots_after, conv, fee_aed=10000, pilot_aed=15000):
    fee, pf = fee_aed / AED, pilot_aed / AED
    clients = cash = pending = 0.0; back = None
    for m in range(1, 61):
        pilots = 0 if m <= 3 else 1 if m <= 6 else 2 if m <= 12 else pilots_after
        clients = clients * 0.97 + pending; pending = pilots * conv
        cost = 200000 / 12 + clients * 50 if m <= 12 else 13000 + clients * 50 + math.ceil(max(0, clients - 15) / 15) * 2500
        cash += clients * fee + pilots * pf - cost
        if back is None and cash >= 0 and m > 1: back = m
    return back
if __name__ == "__main__":
    print("slow", run(1.5, 0.3), "base", run(2, 0.5))
