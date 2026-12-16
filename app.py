"""
Clinic 2027 what-if app. Move the sliders and watch the three decisions:
  #1 promote the 6-visit package in the slow months?   #2 which referral reward?   #3 move to the bigger unit?
Run locally:  streamlit run app.py
"""
import numpy as np, pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import models as m

st.set_page_config(page_title="Clinic 2027 what-if", page_icon="📈", layout="wide")
INK, GOOD, BAD, GREY, BLUE, AMBER = "#222222", "#00875a", "#c8263b", "#9c9c9c", "#257de0", "#d98b00"
usd = lambda v: ("-" if v < 0 else "") + f"${abs(v)/1000:,.0f}K" if abs(v) >= 10000 else ("-" if v < 0 else "") + f"${abs(v):,.0f}"
pct = lambda v: f"{v:.0%}"

# --------------------------------------------------------------------------------------------
# Defaults and scenario presets (the "filter")
# --------------------------------------------------------------------------------------------
DEFAULTS = dict(
    demand=0, hours=0, price=0, cost=0.0, saturday=True, ceiling=82,
    pkg_price=390, resp=(50, 100), cannib=(0, 0), contact_cost=1.50,
    felt=(50, 100), lift=(20, 100), half=(20, 120), redeem=90, ref_rate=10.3, np_value=int(round(np.mean(m.M["referral"]["v_pool"]))),
    rent=(34.0, 38.0), free=True, admin=True, fit_base=48000, per_room=6500, closure=7, move_month=8, rate=8, growth=6, growth_sd=3,
    waitlist=5,
)
PRESETS = {
    "Base case (as in the notebooks)": {},
    "Busy year: demand +15%": dict(demand=15),
    "Lean year: demand -10%, hours -5%": dict(demand=-10, hours=-5),
    "Staff shortage: hours -10%": dict(hours=-10),
    "Price rise: +5%": dict(price=5),
    "Cost squeeze: +$4 a visit": dict(cost=4.0),
    "Packages replace full-price visits (0-30%)": dict(cannib=(0, 30)),
    "Free visit felt at full value": dict(felt=(90, 100)),
    "Growth case for the move: demand +60%, 9% growth": dict(demand=60, growth=9),
    "Cheapest move: no admin hire, 2 free months, $34 rent": dict(admin=False, free=True, rent=(34.0, 34.0)),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

def apply_preset():
    vals = {**DEFAULTS, **PRESETS[st.session_state.preset]}
    for k, v in vals.items():
        st.session_state[k] = v

# --------------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------------
sb = st.sidebar
sb.title("Assumptions")
sb.selectbox("Scenario", list(PRESETS), key="preset", on_change=apply_preset,
             help="Pick a scenario to set the sliders, then fine-tune them.")
sb.subheader("Shared: these move all three decisions")
sb.slider("2027 demand vs forecast (%)", -20, 70, step=5, key="demand",
          help="Part 1's NeuralProphet + SARIMAX forecast = 0%. Higher demand fills the slow months (#1), adds advocates (#2) and fills rooms (#3).")
sb.slider("Practitioner hours vs plan (%)", -15, 15, step=1, key="hours",
          help="Sick days, longer vacations or a departure (negative); extra shifts (positive).")
sb.slider("2027 price change (%)", -5, 10, step=1, key="price", help="Applied to every service's price.")
sb.slider("Direct cost per visit change ($)", -5.0, 10.0, step=0.5, key="cost", help="Today: $24 for an adjustment.")
sb.toggle("Open Saturdays in 2027", key="saturday", help="DC4 + one RMT, 8 hours, serving the weekend waitlist.")
sb.slider("Realistic booking ceiling (%)", 75, 90, step=1, key="ceiling",
          help="SimPy: above about 82% booked, 5% of patients who can't get their time are lost for good.")

with sb.expander("#1 Package promotion"):
    st.slider("Package price ($)", 300, 450, step=10, key="pkg_price")
    st.slider("Outbound response vs in-clinic offer (%)", 20, 100, step=5, key="resp",
              help="History is in-clinic offers; a text or email may convert less.")
    st.slider("Cannibalization of full-price visits (%)", 0, 50, step=5, key="cannib",
              help="Base case 0%: packages are limited so they can't replace full-price visits.")
    st.slider("Outreach cost per contact ($)", 0.0, 5.0, step=0.25, key="contact_cost")
with sb.expander("#2 Referral reward"):
    st.slider("Free visit felt as % of list price", 20, 100, step=5, key="felt")
    st.slider("Most extra referrals a reward can create (%)", 0, 150, step=5, key="lift")
    st.slider("Reward value where half that lift is reached ($)", 5, 200, step=5, key="half")
    st.slider("Referrers who redeem and come back (%)", 50, 100, step=5, key="redeem")
    st.slider("Referrals a month (2026: 10.3)", 4.0, 20.0, step=0.5, key="ref_rate")
    st.slider("First-year GP of a new patient ($)", 100, 600, step=10, key="np_value")
with sb.expander("#3 Move to the 3,000 sq ft unit"):
    st.slider("Rent per sq ft ($)", 30.0, 42.0, step=0.5, key="rent")
    st.toggle("2 free months possible (50/50)", key="free")
    st.toggle("Added admin hire ($46K)", key="admin")
    st.slider("Base fit-out ($)", 30000, 90000, step=1000, key="fit_base")
    st.slider("Fit-out per net-new room ($)", 0, 15000, step=500, key="per_room")
    st.slider("Closure days for the move", 0, 15, key="closure")
    st.select_slider("Move month (2027)", options=list(range(1, 13)), format_func=lambda i: m.MONTHS[i - 1], key="move_month")
    st.slider("Organic growth a year after 2027 (%)", 0, 15, key="growth")
    st.slider("Growth uncertainty (+/- %)", 0, 6, key="growth_sd")
    st.slider("Patients waiting for a weekend slot (%)", 0, 10, key="waitlist")
    st.slider("Discount rate (%)", 4, 14, key="rate")

ss = st.session_state
def shared(src):
    return dict(demand=src["demand"] / 100, hours=src["hours"] / 100, price=src["price"] / 100, cost=float(src["cost"]),
                saturday=bool(src["saturday"]), ceiling=src["ceiling"] / 100)

# --------------------------------------------------------------------------------------------
# Run the models (cached on every input)
# --------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_all(key):
    v = dict(key); S = shared(v)
    pk = m.package(S, price=v["pkg_price"], resp=(v["resp"][0] / 100, v["resp"][1] / 100),
                   cannib=(v["cannib"][0] / 100, v["cannib"][1] / 100), cost_per_contact=v["contact_cost"])
    rf = m.referral(S, felt=(v["felt"][0] / 100, v["felt"][1] / 100), lift=(v["lift"][0] / 100, v["lift"][1] / 100),
                    half=tuple(map(float, v["half"])), redeem=v["redeem"] / 100, ref_per_month=v["ref_rate"],
                    new_patient_value=v["np_value"])
    ex = m.expansion(S, wait_share=v["waitlist"] / 100, rent=tuple(v["rent"]), free_months=(0, 2) if v["free"] else (0,),
                     admin=v["admin"], fit_base=v["fit_base"], per_room=v["per_room"], closure_days=v["closure"],
                     move_month=v["move_month"], rate=v["rate"] / 100, growth=(v["growth"] / 100, v["growth_sd"] / 100))
    return m.forecast(S), pk, rf, ex

freeze = lambda d: tuple((k, tuple(x) if isinstance(x, (list, tuple)) else x) for k, x in sorted(d.items()))
with st.spinner("Re-running the models..."):
    fc, (pk_mc, pk_util, pk_v), (rf_mc, rf_v), ex = run_all(freeze({k: ss[k] for k in DEFAULTS}))
    _, (_, _, pk_b), (_, rf_b), ex_b = run_all(freeze(DEFAULTS))

# --------------------------------------------------------------------------------------------
# Header + "what flipped" banner
# --------------------------------------------------------------------------------------------
st.markdown("""
<style>
.card{border:1px solid #e3e3e3;border-radius:10px;padding:12px 14px;height:100%}
.card h4{margin:0 0 4px 0;font-size:0.85rem;color:#666;font-weight:600;text-transform:uppercase;letter-spacing:.03em}
.card .v{font-size:1.25rem;font-weight:700;color:#222;margin-bottom:4px}
.card .d{font-size:0.85rem;color:#444}
.flip{border-left:6px solid #d98b00;background:#fff8ec}
.same{border-left:6px solid #00875a}
.tag{display:inline-block;font-size:0.72rem;font-weight:700;padding:1px 8px;border-radius:9px;margin-left:6px}
.tag.f{background:#d98b00;color:white}.tag.s{background:#e6f4ee;color:#00875a}
</style>""", unsafe_allow_html=True)
st.title("Clinic 2027: what would change our decisions?")
st.caption("Each slider re-runs the Monte Carlo, the linear program and the NPV live. "
           "The NeuralProphet forecast, XGBoost patient scores and SimPy ceiling are precomputed from the notebooks.")

def card(col, title, now, base, detail):
    flipped = now != base
    tag = '<span class="tag f">CHANGED vs base case</span>' if flipped else '<span class="tag s">same as base case</span>'
    col.markdown(f'<div class="card {"flip" if flipped else "same"}"><h4>{title}{tag}</h4>'
                 f'<div class="v">{now}</div><div class="d">{detail}</div></div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
def pkg_text(v):
    s, d = v["Summer 2027"]["promote"], v["December 2027"]["promote"]
    return {(True, True): "Promote in summer and December", (True, False): "Promote in summer only",
            (False, True): "Promote in December only", (False, False): "Don't promote"}[(s, d)]
def pkg_detail(v):
    parts = [f"{c.split()[0]}: offer to the top {v[c]['depth']}% of the list, median GP {usd(v[c]['gp'])}, chance of a loss {pct(v[c]['loss'])}"
             if v[c]["promote"] else f"{c.split()[0]}: no empty chairs left, so package visits would bump full-price visits"
             for c in m.SLOW]
    if not any(v[c]["promote"] for c in m.SLOW):
        return "Neither window has empty chairs left, so package visits would bump full-price visits."
    return ". ".join(parts) + "."
v1 = pkg_text(pk_v)
yesno = lambda v: tuple(v[c]["promote"] for c in m.SLOW)            # the decision is promote or not; list depth is the detail
card(c1, "#1 Package in slow months", v1, v1 if yesno(pk_v) == yesno(pk_b) else "base", pkg_detail(pk_v))
card(c2, "#2 Referral reward", rf_v["text"], rf_b["text"], rf_v["detail"] + ".")
V = ex["verdict"]
yrs = "already reached" if V["years"] == 0 else ("never at this growth" if not np.isfinite(V["years"]) else f"about {V['years']:.1f} years away")
card(c3, "#3 Move to the bigger unit", V["text"], ex_b["verdict"]["text"],
     f"Chance the 5-year NPV is positive: {pct(V['p_pos'])} (median {usd(V['npv'])}). "
     f"Pays off at {V['payoff']:.2f}x forecast demand, {yrs}." if not np.isnan(V["payoff"]) else
     f"Chance the 5-year NPV is positive: {pct(V['p_pos'])}. The move never beats staying up to 2.5x demand.")
st.write("")

tabs = st.tabs(["2027 forecast", "#1 Package", "#2 Referral", "#3 Move", "Tool scorecard", "What flips each decision"])

# --------------------------------------------------------------------------------------------
# Forecast
# --------------------------------------------------------------------------------------------
with tabs[0]:
    S = shared(ss)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2027 revenue", usd(fc.revenue_adj.sum()), delta=usd(fc.revenue_adj.sum() - m.FC.revenue.sum()))
    k2.metric("2027 gross profit", usd(fc.gp_adj.sum()), delta=usd(fc.gp_adj.sum() - m.FC.gp.sum()))
    k3.metric("Slow-month utilization", f"{fc[fc.month.dt.month.isin([6,7,8,12])].utilization.min():.0%} to "
              f"{fc[fc.month.dt.month.isin([6,7,8,12])].utilization.max():.0%}")
    k4.metric("Demand turned away (over the ceiling)", f"{fc.unserved_min.sum()/60:,.0f} hours")
    fig = go.Figure()
    fig.add_bar(x=fc.label, y=fc.utilization, marker_color=[AMBER if mo in (6, 7, 8, 12) else BLUE for mo in fc.month.dt.month],
                name="booked share of practitioner time", text=[f"{u:.0%}" for u in fc.utilization], textposition="outside")
    fig.add_hline(y=S["ceiling"], line_dash="dot", line_color=BAD, annotation_text=f"realistic ceiling {S['ceiling']:.0%}", annotation_position="top left")
    fig.add_hline(y=0.67, line_dash="dot", line_color=GREY, annotation_text="slow-month target 67%", annotation_position="bottom left")
    fig.update_layout(height=380, yaxis_tickformat=".0%", showlegend=False, margin=dict(t=30, b=10),
                      title="Weekday utilization by month (amber = slow months)")
    st.plotly_chart(fig, width="stretch")
    t = fc[["label", "demand", "capacity", "utilization", "visits_adj", "revenue_adj", "gp_adj"]].rename(columns={
        "label": "month", "demand": "booked minutes", "capacity": "practitioner minutes", "visits_adj": "visits",
        "revenue_adj": "revenue", "gp_adj": "gross profit"})
    st.dataframe(t.style.format({"booked minutes": "{:,.0f}", "practitioner minutes": "{:,.0f}", "utilization": "{:.0%}",
                                 "visits": "{:,.0f}", "revenue": "${:,.0f}", "gross profit": "${:,.0f}"}),
                 hide_index=True, width="stretch")
    st.caption("Forecast = average of NeuralProphet and SARIMAX (Part 1; 2026 back-test error 6.0% and 7.3%). "
               "Revenue and gross profit scale with the demand that fits under the ceiling.")

# --------------------------------------------------------------------------------------------
# #1 Package
# --------------------------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Should we promote the 6-visit package in the slow months, and to whom?")
    cols = st.columns(2)
    for col, camp in zip(cols, m.SLOW):
        d = pk_mc[pk_mc.campaign == camp]
        f = go.Figure()
        f.add_scatter(x=d.depth, y=d["GP P90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        f.add_scatter(x=d.depth, y=d["GP P10"], mode="lines", fill="tonexty", fillcolor="rgba(37,125,224,0.15)", line=dict(width=0), name="80% range")
        f.add_scatter(x=d.depth, y=d["GP median"], mode="lines+markers", line_color=BLUE, name="median")
        f.add_hline(y=0, line_color=INK, line_width=1)
        f.update_layout(height=320, title=f"{camp}: {pk_v[camp]['text']}", xaxis_title="% of contactable list offered (ranked by XGBoost)",
                        yaxis_title="campaign gross profit", yaxis_tickprefix="$", margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.3))
        col.plotly_chart(f, width="stretch")
    u = pk_util.copy(); u["target"] = 0.67
    st.markdown("**How full do the slow months get?**")
    st.dataframe(u.style.format({"without promotion": "{:.0%}", "with promotion": "{:.0%}", "room left (visits)": "{:,.0f}",
                                 "target": "{:.0%}"}), width="stretch")
    st.dataframe(pk_mc.rename(columns={"depth": "top % of list"}).style.format({
        "packages": "{:.0f}", "extra visits": "{:.0f}", "GP median": "${:,.0f}", "GP P10": "${:,.0f}", "GP P90": "${:,.0f}",
        "chance of loss": "{:.0%}", "visits bumped": "{:.0f}"}), hide_index=True, width="stretch")
    with st.expander("Who is at the top of the Summer list? (synthetic patient IDs)"):
        top = m.SCORES[m.SCORES.campaign == "Summer 2027"].groupby("decile").agg(
            patients=("p_buy", "size"), chance_to_buy=("p_buy", "mean"), prior_packages=("prior_packages", "mean"),
            visits_last_year=("visits_365d", "mean"), days_since_visit=("recency_days", "median"))
        st.dataframe(top.style.format({"chance_to_buy": "{:.0%}", "prior_packages": "{:.1f}", "visits_last_year": "{:.1f}",
                                       "days_since_visit": "{:.0f}"}), width="stretch")
    st.caption("If the slow months have no empty chair left (high demand or fewer hours), package visits bump full-price visits, "
               "and that lost margin is charged to the campaign. Packages expire after 3 months; December packages spill into Jan-Feb.")

# --------------------------------------------------------------------------------------------
# #2 Referral
# --------------------------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Which referral reward drives referrals without giving away margin?")
    d = rf_mc.iloc[::-1]
    f = go.Figure()
    f.add_bar(y=d.index, x=d["vs $25 credit"], orientation="h",
              marker_color=[GOOD if v > 0 else (GREY if v == 0 else BAD) for v in d["vs $25 credit"]],
              error_x=dict(type="data", symmetric=False, array=d.P90 - d["vs $25 credit"], arrayminus=d["vs $25 credit"] - d.P10, color=INK),
              hovertemplate="%{y}: %{x:$,.0f}<extra></extra>")
    f.add_vline(x=0, line_color=INK)
    f.update_layout(height=380, title="Gross profit a year vs today's $25 credit (median, bar = 80% range)", xaxis_tickprefix="$",
                    margin=dict(t=40, b=10))
    st.plotly_chart(f, width="stretch")
    sd = lambda v: ("+" if v > 0 else "-" if v < 0 else "") + f"${abs(v):,.0f}"
    st.dataframe(rf_mc.astype({"chance it beats $25": float}).style.format(
        {"referrals a year": "{:.0f}", "channel GP a year": "${:,.0f}", "vs $25 credit": sd, "P10": sd, "P90": sd,
         "chance it beats $25": lambda v: "-" if pd.isna(v) else f"{v:.0%}", "reward cost a year": "${:,.0f}"}), width="stretch")
    st.caption(f"Rule: switch only if an alternative adds at least $250 a year and beats $25 in 60% of runs. "
               f"Slow months with an empty chair for a free visit: {rf_v['spare']:.0%} (otherwise a free visit bumps a paying patient). "
               "A credit is spent on a paid visit; a free visit earns nothing and costs the unit cost.")

# --------------------------------------------------------------------------------------------
# #3 Move
# --------------------------------------------------------------------------------------------
with tabs[3]:
    st.subheader("When does moving to the 3,000 sq ft unit pay off?")
    a, b, c, d_ = st.columns(4)
    a.metric("Chance 5-year NPV > 0", pct(V["p_pos"]))
    b.metric("Median NPV of moving", usd(V["npv"]))
    c.metric("Pay-off point", "never (to 2.5x)" if np.isnan(V["payoff"]) else f"{V['payoff']:.2f}x forecast")
    d_.metric("Extra fixed cost a year", usd(ex["extra"]), help=f"One-off: fit-out {usd(ex['fit'])} + closure {usd(ex['closure'])}")
    x = m.GRID
    f = go.Figure()
    f.add_scatter(x=x, y=ex["stay"], name="best Stay option", line_color=INK)
    f.add_scatter(x=x, y=ex["move"] - ex["extra"] - (ex["fit"] + ex["closure"]) / 5, name="best Move option, after its extra costs", line_color=BLUE)
    if not np.isnan(V["payoff"]):
        f.add_vline(x=V["payoff"], line_dash="dot", line_color=GOOD, annotation_text=f"pays off at {V['payoff']:.2f}x")
    f.add_vline(x=1 + ss.demand / 100, line_dash="dash", line_color=AMBER, annotation_text="your 2027 demand", annotation_position="bottom right")
    f.update_layout(height=360, title="Yearly gross profit (LP, best visit mix under every limit)", xaxis_title="demand vs 2027 forecast",
                    yaxis_tickprefix="$", margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(f, width="stretch")
    l, r = st.columns([1, 1])
    h = go.Figure(go.Histogram(x=ex["npv"], nbinsx=50, marker_color=BLUE))
    h.add_vline(x=0, line_color=BAD)
    h.update_layout(height=300, title="5-year NPV of moving vs staying (Monte Carlo)", xaxis_tickprefix="$", margin=dict(t=40, b=10))
    l.plotly_chart(h, width="stretch")
    tbl = ex["table"].copy()
    tbl["tightest limit in Nov"] = tbl.limits.map(lambda b: ", ".join(sorted(b.get(10, []))) or "demand only")
    r.markdown("**2027 at your demand level, by option**")
    r.dataframe(tbl[["visits", "revenue", "gp", "tightest limit in Nov"]].style.format(
        {"visits": "{:,.0f}", "revenue": "${:,.0f}", "gp": "${:,.0f}"}), width="stretch")
    st.caption("The LP (HiGHS) picks the best visit mix each month under practitioner hours, rooms, rehab stations and demand, all capped at "
               "the realistic ceiling. The NPV draws forecast error (Part 1 under-forecast 2026 by about 4%), growth, rent and free months.")

# --------------------------------------------------------------------------------------------
# Scorecard (the CFO dashboard from Part 5)
# --------------------------------------------------------------------------------------------
with tabs[4]:
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    p = next((q for q in (os.path.join(here, "assets", "Tool_Scorecard_Dashboard.html"),
                          os.path.join(here, "Tool_Scorecard_Dashboard.html")) if os.path.exists(q)), None)
    if p is None:
        st.info("Add Tool_Scorecard_Dashboard.html to the repository to show the scorecard here.")
        st.stop()
    html = open(p, encoding="utf-8").read()
    if hasattr(st, "iframe"):
        st.iframe(html, height=1900)
    else:
        components.html(html, height=1900, scrolling=True)

# --------------------------------------------------------------------------------------------
# What flips each decision: one-at-a-time sweeps of the shared drivers
# --------------------------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Which shared assumption would flip each decision?")
    st.caption("Each row moves one shared assumption across its range, keeping all other sliders where you set them.")
    driver = st.radio("Shared assumption", ["2027 demand vs forecast", "Practitioner hours vs plan", "Price change", "Cost per visit change",
                       "Booking ceiling"],
                      horizontal=True)
    spec = {"2027 demand vs forecast": ("demand", [-20, -10, 0, 10, 20, 30, 40, 50, 60, 70], "{:+d}%"),
            "Practitioner hours vs plan": ("hours", [-15, -10, -5, 0, 5, 10, 15], "{:+d}%"),
            "Price change": ("price", [-5, 0, 2, 5, 8, 10], "{:+d}%"),
            "Cost per visit change": ("cost", [-5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0], "${:+.1f}"),
            "Booking ceiling": ("ceiling", [75, 78, 82, 85, 88, 90], "{:d}%")}[driver]
    st.caption("Each row re-runs every model, so this takes about 10 seconds.")
    if not st.toggle("Run this sensitivity", key="run_sens"):
        st.stop()
    rows = []
    prog = st.progress(0.0)
    for i, val in enumerate(spec[1]):
        vals = {k: ss[k] for k in DEFAULTS}; vals[spec[0]] = val
        _, (_, _, p_), (_, r_), e_ = run_all(freeze(vals))
        rows.append({driver: spec[2].format(val), "#3 pays off at": e_["verdict"]["payoff"],
                     "#1 Summer": p_["Summer 2027"]["text"], "#1 December": p_["December 2027"]["text"],
                     "#2 Reward": r_["text"], "#3 Move": e_["verdict"]["text"],
                     "#3 chance NPV > 0": e_["verdict"]["p_pos"]})
        prog.progress((i + 1) / len(spec[1]))
    prog.empty()
    out = pd.DataFrame(rows)
    def hl(col):
        base = col.iloc[[i for i, v in enumerate(spec[1]) if v == ss[spec[0]]][0]] if ss[spec[0]] in spec[1] else None
        key = lambda v: str(v).split(" to the")[0]
        return ["background-color:#fff3dc" if base is not None and key(v) != key(base) else "" for v in col]
    st.dataframe(out.style.apply(hl, subset=["#1 Summer", "#1 December", "#2 Reward", "#3 Move"]).format({"#3 chance NPV > 0": "{:.0%}", "#3 pays off at": "{:.2f}x"}, na_rep="never"),
                 hide_index=True, width="stretch")
    st.caption("Shaded cells differ from the decision at your current slider setting.")

