"""Smart Canteen Food Waste Planner - Spice Studio edition.
Run:  streamlit run app.py
"""
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="Smart Canteen Planner", page_icon="🍛", layout="wide")

# ============================== THEME ==============================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=Instrument+Sans:wght@400;500;600&display=swap');
:root{--bg:#15110e;--card:#1f1a16;--line:#342c25;--tx:#f4ecdf;--mu:#a29686;
--gold:#f6b73c;--red:#ef5b3b;--leaf:#62c98b;--sky:#6bb7ff}
@property --n{syntax:'<integer>';inherits:false;initial-value:0}
html,body,[class*="css"]{font-family:'Instrument Sans',sans-serif}
h1,h2,h3,.disp{font-family:'Bricolage Grotesque',sans-serif!important;letter-spacing:-.02em}
.stApp{background:radial-gradient(800px 380px at 92% -5%,rgba(246,183,60,.10),transparent),
radial-gradient(700px 400px at -5% 30%,rgba(239,91,59,.07),transparent),var(--bg)}
.block-container{max-width:1280px;padding-top:1.4rem}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#110e0b;border-right:1px solid var(--line)}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.55rem .8rem;border-radius:12px;
margin-bottom:2px;transition:background .2s,transform .2s;cursor:pointer}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(246,183,60,.10);transform:translateX(4px)}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:rgba(246,183,60,.16)}
.logo{display:flex;gap:12px;align-items:center;padding:6px 2px 18px}
.logo b{font:800 18px 'Bricolage Grotesque';line-height:1.1}
.logo small{color:var(--mu);font-size:12px}
.logo i{font-style:normal;width:44px;height:44px;border-radius:14px;display:grid;place-items:center;font-size:24px;
background:linear-gradient(135deg,var(--gold),var(--red));animation:wob 5s ease-in-out infinite}
@keyframes wob{0%,100%{transform:rotate(-6deg)}50%{transform:rotate(6deg)}}
.hero{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:24px;padding:26px 30px;margin-bottom:20px;
background:linear-gradient(120deg,#2a1d12,#1f1a16 55%,#1d2a22)}
.hero h1{margin:0;font-size:clamp(26px,3.2vw,40px);font-weight:800}
.hero p{margin:6px 0 0;color:var(--mu);font-size:15px;max-width:60ch}
.hero:after{content:"";position:absolute;left:0;bottom:0;height:3px;width:100%;
background:linear-gradient(90deg,var(--gold),var(--red),var(--leaf),var(--gold));background-size:300% 100%;animation:flow 6s linear infinite}
@keyframes flow{to{background-position:300% 0}}
.chip{display:inline-block;margin-top:14px;padding:5px 12px;border-radius:99px;font-size:12px;font-weight:600;
background:rgba(246,183,60,.14);color:var(--gold);border:1px solid rgba(246,183,60,.3)}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:18px 20px;
transition:transform .25s,border-color .25s}
.kpi:hover{transform:translateY(-4px);border-color:var(--gold)}
.kpi .l{color:var(--mu);font-size:13px;font-weight:500}
.kpi .v{font:800 34px 'Bricolage Grotesque';margin-top:6px}
.kpi .f{color:var(--mu);font-size:12px;margin-top:2px}
.cnt{counter-reset:n var(--n);animation:cnt 1.4s cubic-bezier(.2,.7,.2,1) forwards}
.cnt:after{content:counter(n)}
@keyframes cnt{from{--n:0}to{--n:var(--to)}}
.plan{background:var(--card);border:1px solid var(--line);border-radius:22px;padding:20px 22px;height:100%}
.plan h3{margin:0;font-size:19px}
.plan .big{font:800 56px/1 'Bricolage Grotesque';color:var(--gold);margin:12px 0 2px}
.plan .sub{color:var(--mu);font-size:13px}
.rng{position:relative;height:10px;border-radius:9px;background:#2b241e;margin:16px 0 6px;overflow:hidden}
.rng span{position:absolute;top:0;bottom:0;border-radius:9px;background:linear-gradient(90deg,var(--leaf),var(--gold));
transform-origin:left;animation:grow 1.2s cubic-bezier(.2,.7,.2,1) both}
@keyframes grow{from{transform:scaleX(0)}}
.tag{display:inline-block;margin:8px 6px 0 0;padding:4px 10px;border-radius:99px;font-size:12px;background:#2b241e;color:#d9cfc0}
.tag.g{background:rgba(98,201,139,.15);color:var(--leaf)}.tag.r{background:rgba(239,91,59,.15);color:var(--red)}
.win{border-radius:20px;padding:20px 24px;margin:6px 0 16px;border:1px solid rgba(98,201,139,.35);
background:linear-gradient(120deg,rgba(98,201,139,.14),rgba(246,183,60,.06))}
.win .big{font:800 38px 'Bricolage Grotesque';color:var(--leaf)}
.note{border-left:4px solid var(--gold);background:rgba(246,183,60,.08);padding:12px 16px;border-radius:10px;font-size:13px;color:#e6d8bd}
.stButton>button{border-radius:12px;font-weight:600;border:1px solid var(--line);transition:transform .2s}
.stButton>button:hover{transform:translateY(-2px);border-color:var(--gold)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}.cnt{--n:var(--to)}}
</style>
""", unsafe_allow_html=True)

GOLD, RED, LEAF, SKY, MUTE = "#f6b73c", "#ef5b3b", "#62c98b", "#6bb7ff", "#a29686"
DATA_PATH = Path(__file__).parent / "data" / "sample_canteen.json"
REQUIRED = ["service_date", "meal_slot", "item_id", "units_prepared", "units_sold",
            "leftover_units", "price_band", "event_flag", "day_type"]
FEATURES = ["dow", "doy", "month", "weekend", "event", "lag_1", "lag_7", "roll_7", "roll_28"]
ND = NormalDist()


# ============================== DATA ==============================
def load_any(src):
    if str(getattr(src, "name", src)).lower().endswith(".csv"):
        return pd.read_csv(src)
    obj = json.load(open(src, encoding="utf-8")) if isinstance(src, Path) else json.load(src)
    if isinstance(obj, dict):
        obj = obj.get("records", obj.get("data", []))
    return pd.DataFrame(obj)


def clean(raw):
    df = raw.copy()
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError("Missing columns: " + ", ".join(miss))
    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    for c in ["units_prepared", "units_sold", "leftover_units", "event_flag"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["service_date", "item_id", "units_prepared", "units_sold", "leftover_units"])
    df["item_id"] = df["item_id"].astype(str).str.strip()
    df["event_flag"] = df["event_flag"].fillna(0).astype(int).clip(0, 1)
    df["reconciled"] = np.isclose(df.units_prepared, df.units_sold + df.leftover_units)
    df["stockout_flag"] = df["stockout_flag"].fillna(False).astype(bool) if "stockout_flag" in df else False
    for c, d in {"unit_cost": 30.0, "selling_price": 50.0, "shortage_penalty": 20.0}.items():
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(d) if c in df else d
    return df.sort_values("service_date").reset_index(drop=True)


def feats(g):
    s = g["sold"]
    g["dow"], g["doy"], g["month"] = g.index.dayofweek, g.index.dayofyear, g.index.month
    g["weekend"] = (g.index.dayofweek >= 5).astype(int)
    g["lag_1"], g["lag_7"] = s.shift(1), s.shift(7)
    g["roll_7"] = s.shift(1).rolling(7, min_periods=3).mean()
    g["roll_28"] = s.shift(1).rolling(28, min_periods=3).mean()
    return g


@st.cache_data(show_spinner=False)
def fit_item(df, item):
    d = df[df.item_id == item].groupby("service_date").agg(
        sold=("units_sold", "sum"), event=("event_flag", "max"), stock=("stockout_flag", "max"),
        cost=("unit_cost", "median"), price=("selling_price", "median"), pen=("shortage_penalty", "median"))
    g = feats(d.asfreq("D"))
    g[["event", "stock"]] = g[["event", "stock"]].fillna(0)
    g[["cost", "price", "pen"]] = g[["cost", "price", "pen"]].ffill().bfill()
    ok = g[(g.stock == 0) & g.sold.notna()].dropna(subset=FEATURES)   # stock-out days are censored -> not used as targets
    if len(ok) < 25:
        return None
    cut = int(len(ok) * 0.8)
    tr, te = ok.iloc[:cut], ok.iloc[cut:]
    m = RandomForestRegressor(n_estimators=200, max_depth=7, min_samples_leaf=2, oob_score=True, random_state=42)
    m.fit(tr[FEATURES], tr.sold)
    oob = tr.sold.to_numpy() - m.oob_prediction_
    pred = m.predict(te[FEATURES])
    t = pd.DataFrame({"actual": te.sold, "pred": pred, "lag7": te.lag_7, "roll7": te.roll_7})
    return dict(model=m, g=g, test=t, sigma=max(1.0, float(np.nanstd(oob))),
                mae=mean_absolute_error(te.sold, pred), mae_base=mean_absolute_error(te.sold, te.roll_7),
                n_train=len(tr), cens=int(g.stock.sum()),
                cost=float(g.cost.iloc[-1]), price=float(g.price.iloc[-1]), pen=float(g.pen.iloc[-1]))


def predict_next(info, event):
    g, s = info["g"], info["g"]["sold"]
    t = g.index.max() + pd.Timedelta(days=1)
    row = dict(dow=t.dayofweek, doy=t.dayofyear, month=t.month, weekend=int(t.dayofweek >= 5), event=int(event),
               lag_1=s.iloc[-1], lag_7=s.get(t - pd.Timedelta(days=7), s.tail(7).mean()),
               roll_7=s.tail(7).mean(), roll_28=s.tail(28).mean())
    return t, max(0.0, float(info["model"].predict(pd.DataFrame([row])[FEATURES])[0]))


def costs_of(info, shortage_x, waste_x):
    co = info["cost"] * waste_x                                   # cost of one leftover unit
    cu = (info["price"] - info["cost"]) + info["pen"] * shortage_x  # cost of one missed sale
    return co, cu


def safe_qty(mu, sig, co, cu):
    cr = cu / (cu + co)
    return max(0, math.ceil(mu + ND.inv_cdf(min(max(cr, .01), .99)) * sig)), cr


def exp_cost(q, mu, sig, co, cu):
    z = (q - mu) / sig
    short = sig * (math.exp(-z * z / 2) / math.sqrt(2 * math.pi) - z * (1 - ND.cdf(z)))
    return (short + q - mu) * co, short * cu


def style(fig, h=330):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#d9cfc0", family="Instrument Sans"), margin=dict(l=6, r=6, t=26, b=6),
                      legend=dict(orientation="h", y=1.14, x=0))
    fig.update_xaxes(gridcolor="#2b241e", zeroline=False)
    fig.update_yaxes(gridcolor="#2b241e", zeroline=False)
    return fig


def kpi(label, value, foot, prefix="", suffix=""):
    st.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{prefix}'
                f'<span class="cnt" style="--to:{int(value)}"></span>{suffix}</div><div class="f">{foot}</div></div>',
                unsafe_allow_html=True)


def emoji(n):
    n = n.lower()
    for k, e in [("rice", "🍚"), ("meal", "🍛"), ("dosa", "🥞"), ("idli", "🍥"), ("biryani", "🍲"),
                 ("samosa", "🥟"), ("poori", "🫓"), ("chapati", "🫓"), ("tea", "🍵"), ("coffee", "☕")]:
        if k in n:
            return e
    return "🍽️"


# ============================== SIDEBAR ==============================
with st.sidebar:
    st.markdown('<div class="logo"><i>🍛</i><div><b>Smart Canteen</b><br><small>Food waste planner</small></div></div>',
                unsafe_allow_html=True)
    page = st.radio("Menu", ["📊 Dashboard", "🎯 Tomorrow's plan", "💰 Cost simulator",
                             "🩺 Data health", "🧪 Model check", "🗺️ Project map"], label_visibility="collapsed")
    st.markdown("##### What-if controls")
    pen_x = st.slider("Shortage penalty ×", 0.0, 4.0, 1.0, 0.25, help="Mentor can raise/lower the cost of a missed sale.")
    waste_x = st.slider("Perishability (waste cost) ×", 0.5, 3.0, 1.0, 0.25, help="Higher = food spoils faster / costs more to throw away.")
    st.markdown("##### Your data")
    up = st.file_uploader("Upload JSON / CSV", type=["json", "csv"])
    st.caption("Without an upload, the built-in synthetic demo data is used.")

try:
    df = clean(load_any(up if up else DATA_PATH))
    source = f"Uploaded: {up.name}" if up else "Synthetic demo data"
except Exception as e:
    st.error(f"Could not read the data. {e}")
    st.stop()
items = sorted(df.item_id.unique())
fits = {i: fit_item(df, i) for i in items}
fits = {i: f for i, f in fits.items() if f}

st.markdown(f'<div class="hero"><h1>How much should we cook tomorrow?</h1>'
            f'<p>Forecast demand, cut leftovers, avoid sold-out lines. Every number comes with a range and a cost.</p>'
            f'<span class="chip">{source} · {df.service_date.min():%d %b} to {df.service_date.max():%d %b %Y}</span></div>',
            unsafe_allow_html=True)
if not fits:
    st.warning("Each item needs about 35 days of non-stock-out records. Upload more data.")
    st.stop()

# ============================== PAGES ==============================
if page.endswith("Dashboard"):
    prep, sold, left = int(df.units_prepared.sum()), int(df.units_sold.sum()), int(df.leftover_units.sum())
    c = st.columns(4)
    with c[0]: kpi("Units cooked", prep, "all items, all days")
    with c[1]: kpi("Units sold", sold, "to customers")
    with c[2]: kpi("Units left over", left, "wasted or discarded")
    with c[3]: kpi("Sold-out days", int(df.stockout_flag.sum()), "item-days that ran out")
    st.write("")
    a, b = st.columns([1.7, 1])
    day = df.groupby("service_date")[["units_prepared", "units_sold", "leftover_units"]].sum()
    with a:
        st.subheader("Daily food movement")
        f = go.Figure()
        for col, nm, clr in [("units_prepared", "Cooked", SKY), ("units_sold", "Sold", LEAF), ("leftover_units", "Left over", GOLD)]:
            f.add_scatter(x=day.index, y=day[col], name=nm, line=dict(color=clr, width=2.6, shape="spline"),
                          fill="tozeroy" if col == "leftover_units" else None, fillcolor="rgba(246,183,60,.12)")
        st.plotly_chart(style(f, 340), width="stretch")
    with b:
        st.subheader("Waste by item")
        it = df.groupby("item_id")[["units_prepared", "leftover_units"]].sum()
        it["rate"] = (it.leftover_units / it.units_prepared * 100).round(1)
        f = go.Figure(go.Bar(x=it.rate, y=it.index, orientation="h", marker_color=[RED, GOLD, LEAF][:0] or GOLD,
                             text=it.rate.astype(str) + "%", textposition="outside"))
        f.update_xaxes(title="Leftover % of cooked")
        st.plotly_chart(style(f, 340), width="stretch")
    if source.startswith("Synthetic"):
        st.markdown('<div class="note">Demo data is synthetic (computer-generated), not real canteen records. '
                    'Say this clearly in the report.</div>', unsafe_allow_html=True)

elif page.endswith("plan"):
    ev = st.toggle("🎪 Event planned tomorrow", value=False, help="Switch off to see what happens when an event is cancelled (AT-02).")
    st.subheader("Cook this much")
    cols = st.columns(len(fits))
    plan = {}
    for col, (it, f) in zip(cols, fits.items()):
        t, mu = predict_next(f, ev)
        _, mu0 = predict_next(f, False)
        _, mu1 = predict_next(f, True)
        co, cu = costs_of(f, pen_x, waste_x)
        q, cr = safe_qty(mu, f["sigma"], co, cu)
        lo, hi = max(0, mu - 1.28 * f["sigma"]), mu + 1.28 * f["sigma"]
        plan[it] = dict(mu=mu, q=q, lo=lo, hi=hi, sig=f["sigma"], co=co, cu=cu)
        span = max(hi, q) * 1.15
        left, width = lo / span * 100, (hi - lo) / span * 100
        with col:
            st.markdown(f'<div class="plan"><h3>{emoji(it)} {it}</h3><div class="big"><span class="cnt" style="--to:{q}"></span></div>'
                        f'<div class="sub">portions to prepare for {t:%a, %d %b}</div>'
                        f'<div class="rng"><span style="left:{left:.0f}%;width:{width:.0f}%"></span></div>'
                        f'<div class="sub">Likely demand {lo:.0f} to {hi:.0f} (best guess {mu:.0f})</div>'
                        f'<span class="tag g">covers ~{cr*100:.0f}% of days</span>'
                        f'<span class="tag">event effect {mu1-mu0:+.0f}</span></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Manager override")
    st.caption("Know something the model doesn't (a closure, a rainy day)? Change the quantity and see the cost impact.")
    oc = st.columns(len(plan))
    rows, tot_m, tot_f = [], 0, 0
    for col, (it, p) in zip(oc, plan.items()):
        with col:
            fq = st.number_input(f"{it}", 0, 5000, int(p["q"]), 1, key=f"ov_{it}")
        wm, sm = exp_cost(p["q"], p["mu"], p["sig"], p["co"], p["cu"])
        wf, sf = exp_cost(fq, p["mu"], p["sig"], p["co"], p["cu"])
        tot_m, tot_f = tot_m + wm + sm, tot_f + wf + sf
        rows.append({"Item": it, "Model advice": p["q"], "Your quantity": fq,
                     "Exp. waste ₹": round(wf), "Exp. lost sales ₹": round(sf), "Exp. total ₹": round(wf + sf)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    d = tot_f - tot_m
    st.markdown(f'<div class="note">Expected cost with your quantities: <b>₹{tot_f:,.0f}</b> vs model advice ₹{tot_m:,.0f} '
                f'({"+" if d>=0 else "-"}₹{abs(d):,.0f}). Assumes normally distributed demand, today\'s penalty ×{pen_x} and waste ×{waste_x}, for one service day.</div>',
                unsafe_allow_html=True)
    f = go.Figure()
    names = list(plan)
    f.add_bar(x=names, y=[plan[n]["mu"] for n in names], name="Expected demand", marker_color=SKY,
              error_y=dict(type="data", symmetric=False, array=[plan[n]["hi"] - plan[n]["mu"] for n in names],
                           arrayminus=[plan[n]["mu"] - plan[n]["lo"] for n in names], color="#d9cfc0"))
    f.add_scatter(x=names, y=[plan[n]["q"] for n in names], name="Safe quantity", mode="markers",
                  marker=dict(size=16, color=GOLD, symbol="diamond"))
    st.plotly_chart(style(f, 320), width="stretch")

elif page.endswith("simulator"):
    st.subheader("Three ways to decide, tested on days the model never saw")
    rows = []
    for it, f in fits.items():
        t = f["test"].copy()
        co, cu = costs_of(f, pen_x, waste_x)
        qs = {"Same as last week": t.lag7.to_numpy(), "7-day average + 10%": np.ceil(t.roll7.to_numpy() * 1.1),
              "Smart plan (model + safety)": np.array([safe_qty(p, f["sigma"], co, cu)[0] for p in t.pred])}
        d = t.actual.to_numpy()
        for nm, q in qs.items():
            rows.append({"Item": it, "Policy": nm, "Waste cost": np.maximum(q - d, 0).sum() * co,
                         "Lost-sales cost": np.maximum(d - q, 0).sum() * cu, "Sold-out days": int((q < d).sum()),
                         "Days": len(d)})
    r = pd.DataFrame(rows)
    r["Total"] = r["Waste cost"] + r["Lost-sales cost"]
    s = r.groupby("Policy")[["Waste cost", "Lost-sales cost", "Total", "Sold-out days", "Days"]].sum()
    s["Days"] = s["Days"].astype(int)
    best = s.drop("Smart plan (model + safety)")["Total"].min()
    save = best - s.loc["Smart plan (model + safety)", "Total"]
    days = int(r[r.Policy == "Same as last week"].Days.sum())
    word = "saves" if save >= 0 else "costs extra"
    st.markdown(f'<div class="win"><div class="big">₹{abs(save):,.0f}</div>The smart plan {word} versus the best simple rule '
                f'across {days} test item-days (shortage ×{pen_x}, waste ×{waste_x}).</div>', unsafe_allow_html=True)
    f = go.Figure()
    f.add_bar(x=s.index, y=s["Waste cost"], name="Waste cost", marker_color=GOLD)
    f.add_bar(x=s.index, y=s["Lost-sales cost"], name="Lost-sales cost", marker_color=RED)
    f.update_layout(barmode="stack")
    st.plotly_chart(style(f, 340), width="stretch")
    st.dataframe(s.round(0).reset_index(), width="stretch", hide_index=True)
    with st.expander("Per-item breakdown"):
        st.dataframe(r.round(0), width="stretch", hide_index=True)
    st.markdown('<div class="note">Assumptions (NFR-02): waste = unit cost × waste multiplier per leftover; lost sales = (price − cost + shortage penalty × multiplier) per missed unit; '
                'horizon = the last 20% of days per item; stock-out days excluded because true demand is hidden there. Food-safety and shelf-life limits are not judged by this tool.</div>',
                unsafe_allow_html=True)

elif page.endswith("health"):
    ok = int(df.reconciled.sum())
    c = st.columns(3)
    with c[0]: kpi("Records checked", len(df), "rows in the log")
    with c[1]: kpi("Prepared = Sold + Leftover", ok, f"{len(df)-ok} rows fail" if len(df) != ok else "all rows pass")
    with c[2]: kpi("Censored (sold-out) rows", int(df.stockout_flag.sum()), "true demand is higher than sales")
    st.write("")
    it = st.selectbox("Item", list(fits))
    g = fits[it]["g"].dropna(subset=["sold"])
    f = go.Figure()
    f.add_scatter(x=g.index, y=g.sold, mode="lines", name="Units sold", line=dict(color=SKY, width=2))
    so = g[g.stock == 1]
    f.add_scatter(x=so.index, y=so.sold, mode="markers", name="Sold out: demand was higher",
                  marker=dict(color=RED, size=11, symbol="x"))
    st.plotly_chart(style(f, 340), width="stretch")
    st.caption("Red marks: sales stopped because food ran out. The model never treats these days as the true demand (AT-01).")
    base = g.sold.rolling(28, min_periods=7).mean().shift(1)
    z = ((g.sold - base) / g.sold.std()).abs().dropna()
    if len(z):
        dd = z.idxmax()
        st.markdown(f'<div class="note"><b>Most surprising day for {it}:</b> {dd:%A, %d %b %Y}. Sold {g.sold[dd]:.0f} '
                    f'while the recent average was {base[dd]:.0f}. Write the reason (event, rain, exam) in your report.</div>',
                    unsafe_allow_html=True)
    bad = df[~df.reconciled]
    if len(bad):
        st.error(f"{len(bad)} rows break Prepared = Sold + Leftover. Check the log for other disposal (spoilage, staff meals).")
        st.dataframe(bad, width="stretch", hide_index=True)
    with st.expander("See all records"):
        st.dataframe(df, width="stretch", hide_index=True)

elif page.endswith("check"):
    st.subheader("Is the model better than a simple average?")
    ev = pd.DataFrame([{"Item": i, "Model error (MAE)": f["mae"], "7-day average error": f["mae_base"],
                        "Test days": len(f["test"]), "Training days": f["n_train"]} for i, f in fits.items()]).round(2)
    f = go.Figure()
    f.add_bar(x=ev.Item, y=ev["Model error (MAE)"], name="Random Forest", marker_color=GOLD)
    f.add_bar(x=ev.Item, y=ev["7-day average error"], name="7-day average", marker_color=SKY)
    f.update_layout(barmode="group")
    st.plotly_chart(style(f, 310), width="stretch")
    st.dataframe(ev, width="stretch", hide_index=True)
    st.caption("MAE = average mistake in portions per day. Lower is better. Test days come after training days in time, so nothing from the future leaks in.")
    it = st.selectbox("Actual vs predicted", list(fits))
    t = fits[it]["test"]
    f = go.Figure()
    f.add_scatter(x=t.index, y=t.actual, name="Actual", line=dict(color=LEAF, width=2.6))
    f.add_scatter(x=t.index, y=t.pred, name="Model", line=dict(color=GOLD, width=2.6, dash="dot"))
    st.plotly_chart(style(f, 300), width="stretch")

else:
    st.subheader("Where each requirement is shown")
    st.dataframe(pd.DataFrame([
        ["FR-01", "Prepared = Sold + Leftover check", "Data health"],
        ["FR-02", "Rolling baseline + Random Forest", "Model check"],
        ["FR-03", "Safe quantity rule, stock-out censoring", "Tomorrow's plan, Data health"],
        ["FR-04", "Waste vs lost-sales cost, 3 policies", "Cost simulator"],
        ["FR-05", "Uncertainty range + manager override", "Tomorrow's plan"],
        ["NFR-02", "Costs, assumptions and horizon stated", "Cost simulator footer"],
        ["AT-01", "Best seller sells out early", "Data health (red marks)"],
        ["AT-02", "Event cancelled", "Tomorrow's plan, event toggle"],
        ["AT-03", "Shortage penalty changed", "Sidebar slider, Plan and Simulator"],
        ["CP-5", "Perishability changed live", "Sidebar slider"]],
        columns=["ID", "What it proves", "Where"]), width="stretch", hide_index=True)

st.caption("Educational prototype. Forecasts are estimates; a manager must review quantities and food safety before cooking.")
