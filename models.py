"""
Live models behind the Streamlit app. Everything here runs in about a second.
The slow models (NeuralProphet forecast, XGBoost patient scores, SimPy ceiling) are precomputed by tools/precompute.py
and read from ./data.

Shared assumptions (the sidebar) arrive as one dict `S`:
    demand   : 2027 demand vs the Part 1 forecast, e.g. 0.10 = +10%
    hours    : practitioner hours vs plan, e.g. -0.05 = 5% fewer hours (sick days, a departure, longer vacations)
    price    : 2027 price change, e.g. 0.03 = +3%
    cost     : change in direct cost per visit, $
    saturday : open Saturdays in 2027 (True/False)
    ceiling  : realistic share of practitioner time that can be booked (SimPy: 82%)
"""
import json, os
import numpy as np, pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
# Files live in ./data; if they were uploaded to the repository root instead, look there too.
DATA = os.path.join(HERE, "data") if os.path.exists(os.path.join(HERE, "data", "model_inputs.json")) else HERE
M = json.load(open(os.path.join(DATA, "model_inputs.json")))
FC = pd.read_csv(os.path.join(DATA, "forecast_2027.csv"), parse_dates=["month"])
SCORES = pd.read_csv(os.path.join(DATA, "package_scores_2027.csv"))
SIMPY = pd.read_csv(os.path.join(DATA, "simpy_ceiling.csv"))
BACKTEST = pd.read_csv(os.path.join(DATA, "backtest_2026.csv"), parse_dates=["date"])

BASE = dict(demand=0.0, hours=0.0, price=0.0, cost=0.0, saturday=True, ceiling=round(M["lp"]["CEILING"], 2))
SLOW = {"Summer 2027": [6, 7, 8], "December 2027": [12]}
MONTHS = pd.date_range("2027-01-01", periods=12, freq="MS").strftime("%b").tolist()


# --------------------------------------------------------------------------------------------
# 2027 forecast, adjusted for the shared assumptions
# --------------------------------------------------------------------------------------------
def forecast(S):
    f = FC.copy()
    f["label"] = MONTHS
    f["demand"] = f.demand_min * (1 + S["demand"])
    f["capacity"] = f.capacity_min * (1 + S["hours"])
    f["utilization"] = f.demand / f.capacity
    f["served"] = np.minimum(f.demand, S["ceiling"] * f.capacity)          # demand above the ceiling is turned away
    f["unserved_min"] = f.demand - f.served
    k = f.served / f.demand_min
    f["visits_adj"] = f.visits * k
    f["revenue_adj"] = f.revenue * k * (1 + S["price"])
    f["gp_adj"] = f.gp * k + f.revenue * k * S["price"] - f.visits_adj * S["cost"]
    return f


# --------------------------------------------------------------------------------------------
# #1  Package promotion in the slow months
# --------------------------------------------------------------------------------------------
DEPTHS = [10, 20, 30, 50, 100]

def package(S, price=390.0, resp=(0.5, 1.0), cannib=(0.0, 0.0), cost_per_contact=1.5, campaign_fixed=300.0,
            n=3000, seed=42):
    P = M["package"]; rng = np.random.default_rng(seed)
    unit_cost = P["unit_cost"] + S["cost"]
    list_price = P["list_price"] * (1 + S["price"])
    pool = np.array(P["visits_pool"], float); mu, sd = pool.mean(), pool.std()
    f = forecast(S)
    rows, util = [], []
    for camp, months in SLOW.items():
        w = f[f.month.dt.month.isin(months)]
        share_in_window = 1.0 if camp.startswith("Summer") else 1 / 3        # December packages spill into Jan and Feb
        # package visits land within 3 months of purchase: Jun-Aug for summer, Dec-Feb for December
        land = f[f.month.dt.month.isin(months + ([1, 2] if camp.startswith("Dec") else []))]
        free_visits = max(0.0, S["ceiling"] * land.capacity.sum() - land.demand.sum()) / P["min_per_visit"]
        sc = SCORES[SCORES.campaign == camp].sort_values("p_buy", ascending=False).p_buy.values
        calib = np.clip(rng.normal(1.0, 0.15, n), 0.5, 1.5)
        r = rng.uniform(resp[0], max(resp), n)
        c = rng.uniform(cannib[0], max(cannib), n)
        for d in DEPTHS:
            p = sc[: int(len(sc) * d / 100)]
            buyers = rng.binomial(1, np.clip(np.outer(calib * r, p), 0, 1)).sum(axis=1)
            used = np.maximum(0, buyers * mu + np.sqrt(buyers) * sd * rng.standard_normal(n))
            displaced = np.maximum(0, used - free_visits)     # no empty chair: package visit bumps a full-price one
            gp = (buyers * price - used * unit_cost - c * used * (list_price - unit_cost)
                  - displaced * (list_price - unit_cost) - (len(p) * cost_per_contact + campaign_fixed))
            rows.append({"campaign": camp, "depth": d, "contacts": len(p), "packages": np.median(buyers),
                         "extra visits": np.median(used), "GP median": np.median(gp), "GP P10": np.percentile(gp, 10),
                         "GP P90": np.percentile(gp, 90), "chance of loss": (gp < 0).mean(),
                         "visits bumped": np.median(displaced)})
        best = max((x for x in rows if x["campaign"] == camp), key=lambda x: x["GP median"])
        with_p = w.demand.sum() / w.capacity.sum()
        pkg_min = best["extra visits"] * P["min_per_visit"] * share_in_window
        util.append({"campaign": camp, "without promotion": with_p - pkg_min / w.capacity.sum(), "with promotion": with_p,
                     "room left (visits)": free_visits})
    mc = pd.DataFrame(rows); util = pd.DataFrame(util).set_index("campaign")
    verdict = {}
    for camp in SLOW:
        d = mc[mc.campaign == camp]
        # smallest list that earns within 3% of the best median: past that, extra contacts add almost nothing
        top_gp = d["GP median"].max()
        b = d[d["GP median"] >= top_gp - 0.03 * abs(top_gp)].sort_values("depth").iloc[0]
        ok = b["GP median"] > 0 and b["chance of loss"] < 0.25
        verdict[camp] = {"promote": bool(ok), "depth": int(b.depth), "gp": float(b["GP median"]), "loss": float(b["chance of loss"]),
                         "text": f"Promote to the top {int(b.depth)}%" if ok else "Don't promote"}
    return mc, util, verdict


# --------------------------------------------------------------------------------------------
# #2  Referral reward
# --------------------------------------------------------------------------------------------
def referral(S, felt=(0.5, 1.0), lift=(0.2, 1.0), half=(20.0, 120.0), redeem=0.9, ref_per_month=None,
             new_patient_value=None, n=4000, seed=2027):
    R = M["referral"]; rng = np.random.default_rng(seed)
    p, dc = S["price"], S["cost"]
    l_adj, c_adj = R["adj"][0] * (1 + p), R["adj"][1] + dc
    l_mas, c_mas = R["massage"][0] * (1 + p), R["massage"][1] + dc
    l_prd, c_prd = R["product"]
    # Is there an empty chair in the slow months for a free visit? If not, it bumps a paying patient.
    f = forecast(S); slow = f[f.month.dt.month.isin([6, 7, 8, 12])]
    spare = float((slow.utilization < S["ceiling"]).mean())
    free_cost = lambda l, c: spare * c + (1 - spare) * l
    opts = {   # name: (perceived value, kind, cost to clinic per reward, GP of the redemption visit)
        "No reward": (0.0, "credit", 0.0, 0.0),
        "$15 credit": (15.0, "credit", 15.0, l_adj - 15 - c_adj),
        "$25 credit (current)": (25.0, "credit", 25.0, l_adj - 25 - c_adj),
        "$40 credit": (40.0, "credit", 40.0, l_adj - 40 - c_adj),
        "Free adjustment (slow months)": (l_adj, "free", free_cost(l_adj, c_adj), -free_cost(l_adj, c_adj)),
        "Free 60-min massage": (l_mas, "free", free_cost(l_mas, c_mas), -free_cost(l_mas, c_mas)),
        "Product gift": (l_prd, "free", c_prd, -c_prd),
    }
    rate = (ref_per_month or R["ref_per_month"]) * rng.normal(1, 0.10, n) * (1 + 0.5 * S["demand"])  # busier clinic, more advocates
    pool = np.array(R["v_pool"])
    if new_patient_value:
        pool = pool * new_patient_value / pool.mean()
    V = rng.choice(pool, (n, 100)).mean(axis=1) + R["new_patient_visits"] * (p * 85.0 - dc)
    ml, hs, fv = rng.uniform(*lift, n), rng.uniform(*half, n), rng.uniform(felt[0], max(felt), n)
    resp = lambda v: ml * v / (v + hs)
    base = rate / (1 + resp(25.0 * 0.95))
    res = {}
    for name, (pv, kind, cost, rgp) in opts.items():
        perceived = pv * (fv if kind == "free" else 0.95)
        ref_yr = 12 * base * (1 + resp(perceived))
        gp = ref_yr * (V + redeem * rgp) if pv > 0 else ref_yr * V
        res[name] = (ref_yr, gp, ref_yr * redeem * cost)
    cur = res["$25 credit (current)"][1]
    rows = [{"reward": k, "referrals a year": np.median(r), "channel GP a year": np.median(g),
             "vs $25 credit": np.median(g - cur), "P10": np.percentile(g - cur, 10), "P90": np.percentile(g - cur, 90),
             "chance it beats $25": (g > cur).mean() if k != "$25 credit (current)" else np.nan, "reward cost a year": np.median(c)}
            for k, (r, g, c) in res.items()]
    mc = pd.DataFrame(rows).set_index("reward").sort_values("vs $25 credit", ascending=False)
    challengers = mc.drop("$25 credit (current)")
    top = challengers.index[0]; t = challengers.iloc[0]
    switch = t["vs $25 credit"] >= 250 and t["chance it beats $25"] >= 0.60
    verdict = {"keep": not switch, "best": top if switch else "$25 credit (current)", "spare": spare,
               "text": f"Switch to {top}" if switch else "Keep the $25 credit",
               "detail": f"best alternative {top}: {t['vs $25 credit']:+,.0f} a year, beats $25 in {t['chance it beats $25']:.0%} of runs"}
    return mc, verdict


# --------------------------------------------------------------------------------------------
# #3  Move to the 3,000 sq ft unit: LP + demand sweep + Monte Carlo NPV
# --------------------------------------------------------------------------------------------
L = M["lp"]; SERV = L["DC_SERV"] + L["RMT_SERV"]; DUR = L["DUR"]; OPEN = L["OPEN"]
CAP = pd.DataFrame(L["CAP"]); DEM = pd.DataFrame(L["DEM_WD"])[SERV]

def options(sat):
    tag = " + Saturdays" if sat else ""
    out = {}
    for lay, nm in (("current", "Stay"), ("new", "Move")):
        for hd, hr, h in ((0, 0, ""), (1, 0, " + DC hire"), (1, 1, " + DC + RMT hire")):
            out[f"{nm}{tag}{h}"] = dict(layout=lay, sat=sat, hire_dc=hd, hire_rmt=hr)
    return out

def solve_year(opt, mult, S, wait_share, detail=False):
    """One LP for all 12 months of 2027 (months are independent blocks). Returns yearly GP (and details)."""
    T = ["wd", "sat"] if opt["sat"] else ["wd"]
    gp = np.array([L["GP"][s] + S["price"] * L["REV"][s] - S["cost"] for s in SERV])
    nv = len(SERV) * len(T); N = 12 * nv
    idx = lambda m, s, t: m * nv + T.index(t) * len(SERV) + s
    rows, rhs, names = [], [], []
    def add(coefs, b, name):
        rows.append(coefs); rhs.append(b); names.append(name)
    ce, hm = S["ceiling"], 1 + S["hours"]
    for m in range(12):
        c = CAP.iloc[m]
        for t in T:
            days = c.days if t == "wd" else c.saturdays
            dc_min = (c.DC_min * hm + opt["hire_dc"] * 480 * days) if t == "wd" else 480 * days
            dc4_min = c.DC4_min * hm if t == "wd" else 480 * days
            rmt_min = (c.RMT_min * hm + opt["hire_rmt"] * 360 * days) if t == "wd" else 360 * days
            dc = {idx(m, i, t): DUR[s] for i, s in enumerate(SERV) if s in L["DC_SERV"]}
            rm = {idx(m, i, t): DUR[s] for i, s in enumerate(SERV) if s in L["RMT_SERV"]}
            add(dc, ce * dc_min, (m, "DC hours", t))
            add({k: v for k, v in dc.items() if SERV[k % len(SERV)] != "S02"}, ce * (dc_min - dc4_min), (m, "DC hours excl. DC4", t))
            add(rm, ce * rmt_min, (m, "RMT hours", t))
            room = {k: v for k, v in dc.items() if SERV[k % len(SERV)] not in L["REHAB"]}
            if opt["layout"] == "current":
                add(room, ce * 3 * OPEN * days, (m, "chiro rooms", t)); add(rm, ce * 2 * OPEN * days, (m, "massage rooms", t)); st = 2
            else:
                add({**room, **rm}, ce * 6 * OPEN * days, (m, "treatment rooms", t)); st = 3
            add({idx(m, SERV.index("S06"), t): DUR["S06"]}, ce * st * OPEN * days, (m, "rehab stations", t))
    A = lil_matrix((len(rows), N))
    for r, coefs in enumerate(rows):
        for k, v in coefs.items():
            A[r, k] = v
    ub = np.zeros(N)
    for m in range(12):
        for i, s in enumerate(SERV):
            ub[idx(m, i, "wd")] = DEM.iloc[m][s] * mult
            if opt["sat"]:
                ub[idx(m, i, "sat")] = L["SAT_PER_SHARE"][s] * wait_share
    cvec = -np.tile(np.concatenate([gp] * len(T)), 12)
    res = linprog(cvec, A_ub=A.tocsr(), b_ub=rhs, bounds=list(zip(np.zeros(N), ub)), method="highs")
    total = -res.fun
    if not detail:
        return total
    x = res.x
    rev = np.array([L["REV"][s] * (1 + S["price"]) for s in SERV])
    revenue = float((x.reshape(12, len(T), len(SERV)) * rev).sum())
    marg = -res.ineqlin.marginals
    binding = {}
    for (m, nm, t), mv in zip(names, marg):
        if mv > 1e-6:
            binding.setdefault(m, set()).add(nm + (" (Sat)" if t == "sat" else ""))
    return total, float(x.sum()), revenue, binding

GRID = np.round(np.arange(0.9, 2.51, 0.1), 2)

def lease_costs(S, rent=36.0, admin=True, fit_base=48000.0, per_room=6500.0, closure_days=7, move_month=8):
    Q = M["lease"]
    extra = Q["sqft_new"] * (rent + Q["cam"]) - Q["rent_now"] + (Q["admin"] if admin else 0) + Q["util_now"] * (Q["sqft_new"] / Q["sqft_now"] - 1)
    f = forecast(S).iloc[move_month - 1]
    closure = closure_days * f.revenue_adj / f.business_days
    fit = fit_base + per_room * Q["net_new_rooms"]
    return extra, fit, closure

def expansion(S, wait_share=0.05, rent=(34.0, 38.0), free_months=(0, 2), admin=True, fit_base=48000.0, per_room=6500.0,
              closure_days=7, move_month=8, rate=0.08, growth=(0.06, 0.03), term_years=5, n=4000, seed=2027):
    opts = options(S["saturday"])
    table = []
    for nm, o in opts.items():
        gp, v, r, b = solve_year(o, 1 + S["demand"], S, wait_share, detail=True)
        table.append({"option": nm, "visits": v, "revenue": r, "gp": gp,
                      "limits": b})
    table = pd.DataFrame(table).set_index("option")
    sweep = pd.DataFrame({nm: [solve_year(o, g, S, wait_share) for g in GRID] for nm, o in opts.items()}, index=GRID)
    stay = sweep[[c for c in sweep if c.startswith("Stay")]].max(axis=1).values
    move = sweep[[c for c in sweep if c.startswith("Move")]].max(axis=1).values
    mid_rent = float(np.mean(rent))
    extra, fit, closure = lease_costs(S, mid_rent, admin, fit_base, per_room, closure_days, move_month)
    gain = move - extra - (fit + closure) / term_years - stay
    payoff = float(np.interp(0, gain, GRID)) if (gain > 0).any() and gain[0] < 0 else (float(GRID[0]) if gain[0] >= 0 else np.nan)
    now = 1 + S["demand"]
    if np.isnan(payoff):
        years = np.nan
    elif payoff <= now:
        years = 0.0
    else:
        years = np.log(payoff / now) / np.log(1 + growth[0]) if growth[0] > 0 else np.inf

    # Monte Carlo NPV, vectorised
    Q = M["lease"]; rng = np.random.default_rng(seed)
    months_ = np.arange(12 * term_years); disc = (1 + rate) ** (-(months_ + 1) / 12)
    err = rng.normal(1.04 * (1 + S["demand"]), 0.05, n); gr = rng.normal(growth[0], growth[1], n)
    rpsf = rng.uniform(rent[0], max(rent), n); free = rng.choice(np.array(free_months), n)
    t_years = (move_month - 1 + months_[::12]) / 12
    g_path = err[:, None] * (1 + gr[:, None]) ** t_years[None, :]
    gap = (np.interp(g_path, GRID, move) - np.interp(g_path, GRID, stay)).repeat(12, axis=1)[:, : len(months_)] / 12
    esc = 1.03 ** (months_ // 12)
    rent_new = Q["sqft_new"] * rpsf[:, None] / 12 * esc[None, :]
    rent_new = np.where(months_[None, :] < free[:, None], 0, rent_new)
    fixed = rent_new + (Q["sqft_new"] * Q["cam"] - Q["rent_now"] + (Q["admin"] if admin else 0)
                        + Q["util_now"] * (Q["sqft_new"] / Q["sqft_now"] - 1)) / 12 * esc[None, :]
    cum = -(fit + closure) + np.cumsum((gap - fixed) * disc[None, :], axis=1)
    npv = cum[:, -1]
    pays = (cum > 0).any(axis=1)
    p_pos = float((npv > 0).mean())
    move_now = p_pos >= 0.5
    best_stay = table[table.index.str.startswith("Stay")].gp.idxmax()
    verdict = {"move": bool(move_now), "p_pos": p_pos, "npv": float(np.median(npv)), "payoff": payoff, "years": years,
               "best_stay": best_stay,
               "text": "Move in 2027" if move_now else "Stay in 2027"}
    return dict(table=table, sweep=sweep, stay=stay, move=move, extra=extra, fit=fit, closure=closure, gain=gain,
                npv=npv, pays=pays, verdict=verdict)
