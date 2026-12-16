"""
Re-runs the Part 2, 3 and 4 notebooks' code and exports what the Streamlit app needs into ../data.
The slow models (XGBoost scoring, SimPy, NeuralProphet) stay here; the app only reads their results.

Usage (from the repository root, with the two clinic workbooks and the Part 1-4 output workbooks in ./inputs):
    python tools/precompute.py
"""
import json, os, sys, shutil, tempfile
import matplotlib; matplotlib.use("Agg")
import nbformat, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "inputs")
NOTEBOOKS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "notebooks")
OUT = os.path.join(ROOT, "data"); os.makedirs(OUT, exist_ok=True)

def run_notebook(path, workdir):
    ns = {"display": lambda *a, **k: None, "__name__": "__nb__"}
    cwd = os.getcwd(); os.chdir(workdir)
    try:
        for cell in nbformat.read(path, as_version=4).cells:
            if cell.cell_type != "code" or "pip\", \"install" in cell.source or "os.kill" in cell.source:
                continue
            exec(compile(cell.source, path, "exec"), ns)
    finally:
        os.chdir(cwd)
    import matplotlib.pyplot as plt; plt.close("all")
    return ns

work = tempfile.mkdtemp()
for f in os.listdir(INPUTS):
    if f.endswith(".xlsx"): shutil.copy(os.path.join(INPUTS, f), work)

print("Part 2 (package targeting)...")
p2 = run_notebook(os.path.join(NOTEBOOKS, "W6_Part2_Package_Targeting.ipynb"), work)
print("Part 3 (referral reward)...")
p3 = run_notebook(os.path.join(NOTEBOOKS, "W6_Part3_Referral_Reward.ipynb"), work)
print("Part 4 (expansion payoff)...")
p4 = run_notebook(os.path.join(NOTEBOOKS, "W6_Part4_Expansion_Payoff.ipynb"), work)

# ---- Part 1 forecast (read from its output workbook) ----
fc = pd.read_excel(os.path.join(work, "Clinic_2027_Forecast.xlsx"), "Forecast_2027")
fc[["month", "demand_min", "demand_lo", "demand_hi", "capacity_min", "business_days", "visits", "revenue", "gp"]].to_csv(
    os.path.join(OUT, "forecast_2027.csv"), index=False)
bt = pd.read_excel(os.path.join(work, "Clinic_2027_Forecast.xlsx"), "Backtest_detail")
bt.to_csv(os.path.join(OUT, "backtest_2026.csv"), index=False)

# ---- Part 2: scored contactable lists (synthetic patient ids only) ----
cols = ["patient_id", "p_buy", "decile", "recency_days", "visits_365d", "prior_packages", "insurance", "age_band", "acquisition_source"]
lists = pd.concat([sc.reset_index()[cols].assign(campaign=camp) for camp, sc in p2["lists"].items()])
lists.to_csv(os.path.join(OUT, "package_scores_2027.csv"), index=False)

# ---- Part 4: LP inputs ----
CAP, DEM_WD = p4["CAP"], p4["DEM_WD"]
sat_dem = p4["dem_sat"](1.0).iloc[0]            # weekend visits per month per 100% waitlist share
pl26 = p4["p26"]
m = {
    "package": {"price": float(p2["PKG_PRICE"]), "unit_cost": float(p2["unit_cost"]), "list_price": float(p2["list_price"]),
                "visits_pool": [int(v) for v in p2["visits_pool"]], "min_per_visit": float(p2["min_per_visit"]),
                "cost_per_contact": float(p2["COST_PER_CONTACT"]), "campaign_fixed": float(p2["CAMPAIGN_FIXED"])},
    "referral": {"ref_per_month": float(p3["REF_PER_MONTH"]), "v_pool": [float(x) for x in p3["V_POOL"]],
                 "new_patient_visits": float(p3["v"].visits.mean()),
                 "adj": [float(p3["l_adj"]), float(p3["c_adj"])], "massage": [float(p3["l_mas"]), float(p3["c_mas"])],
                 "product": [float(p3["l_prd"]), float(p3["c_prd"])], "redeem": float(p3["REDEEM"])},
    "lp": {"DUR": p4["DUR"], "DC_SERV": p4["DC_SERV"], "RMT_SERV": p4["RMT_SERV"], "REHAB": p4["REHAB"],
           "GP": {k: float(v) for k, v in p4["GP"].items()}, "REV": {k: float(p4["REV"][k]) for k in p4["SERV"]},
           "OPEN": float(p4["OPEN"]), "CEILING": float(p4["CEILING"]),
           "CAP": CAP.reset_index(drop=True).astype(float).to_dict(orient="list"),
           "DEM_WD": DEM_WD.reset_index(drop=True).astype(float).to_dict(orient="list"),
           "SAT_PER_SHARE": {k: float(v) for k, v in sat_dem.items()}, "WAIT_SHARE": float(p4["WAIT_SHARE"])},
    "lease": {"rent_now": float(p4["RENT_NOW"]), "util_now": float(p4["UTIL_NOW"]), "sqft_new": float(p4["SQFT_NEW"]),
              "sqft_now": float(p4["SQFT_NOW"]), "rent_lo": float(p4["r_lo"]), "rent_hi": float(p4["r_hi"]), "cam": float(p4["CAM"]),
              "admin": float(p4["ADMIN"]), "net_new_rooms": int(p4["NET_NEW_ROOMS"]), "term_years": int(p4["TERM_YEARS"]),
              "move_month": int(p4["MOVE_MONTH"])},
    "notebook_results": {"payoff_multiple": float(p4["G_STAR"]), "npv_median": float(np.median(p4["npv"])),
                         "p_npv_positive": float(p4["P_POS"]), "best_reward": str(p3["BEST"])},
}
with open(os.path.join(OUT, "model_inputs.json"), "w") as f:
    json.dump(m, f, indent=1)
p4["simres"].to_csv(os.path.join(OUT, "simpy_ceiling.csv"), index=False)
print("Saved to", OUT, os.listdir(OUT))
