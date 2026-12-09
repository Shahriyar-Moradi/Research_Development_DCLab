import math
AED=3.6725
def run(price_aed, pilots_after, conv, pilot_aed=5000, churn=0.03, months=60, y1_cost=200000/12, later_fixed=9000,
        compute=50, founder_cap=15, helper_cost=2500, helper_per=15):
    fee=price_aed/AED; pf=pilot_aed/AED
    clients=0.0; cash=0.0; pending=0.0; payback=None; out={}; firstpos=None
    for m in range(1,months+1):
        pilots=0 if m<=2 else 2 if m<=5 else 3 if m<=12 else pilots_after
        clients=clients*(1-churn)+pending; pending=pilots*conv
        rev=clients*fee+pilots*pf
        if m<=12: cost=y1_cost+clients*compute
        else: cost=later_fixed+clients*compute+math.ceil(max(0,clients-founder_cap)/helper_per)*helper_cost
        profit=rev-cost; cash+=profit
        if firstpos is None and profit>0: firstpos=m
        if payback is None and cash>=0 and m>1: payback=m
        if m in (12,24,36): out[m]=(round(clients),round(clients*fee*12/1000),round(profit/1000,1))
    return out,firstpos,payback
for g,(pa,cv) in {"BASE 3 pilots/mo 50%":(3,0.5),"SLOW 2 pilots/mo 30%":(2,0.3),"FAST 5 pilots/mo 50%":(5,0.5)}.items():
    print(g)
    for p in (2500,3500,5000,7000):
        o,f,pb=run(p,pa,cv)
        print(f"  AED {p}: m12 {o[12]}  m24 {o[24]}  m36 {o[36]}  first+ {f}  back {pb}")
