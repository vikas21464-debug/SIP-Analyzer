# ============================================================
# Valuation-linked SIP Planner  |  Streamlit + Plotly
# - Enter your corpus, normal monthly SIP and SIP duration
# - The app reads the monthly valuation ratio (previous month's average CMP / 124 DMA,
#   the same number the Breakout & Valuation Analyzer uses) of an index, stock or mutual fund
# - Two SIP styles:
#     1) Normal SIP, raise when cheap: normal SIP at or above 1.00 and down to 0.90; the SIP is
#        raised in steps only below 0.90.
#     2) Invest only when cheap: SIP only in months when the ratio is below 1.00 (or your own level);
#        months at or above it are skipped. Skipped SIPs can be added to the next SIP month (catch-up),
#        and the raise-when-very-cheap steps can be kept or switched off.
#   Extra money always comes from the part of the corpus not needed for the remaining normal SIPs.
# Data: Yahoo Finance (stocks, indices) and mfapi.in (AMFI mutual-fund NAV)
# ============================================================
import html as _html
import logging
import math
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

st.set_page_config(page_title="Valuation-linked SIP Planner", page_icon="🗓️", layout="wide")

# ------------------------------------------------------------
# Theme (Auto follows Streamlit's theme; can be overridden)
# ------------------------------------------------------------
LIGHT = dict(
    mode="light", bg="#ffffff", side="#f4f7fa", card="#ffffff", border="#e3e9ef",
    ink="#13293d", muted="#6b7c8f", up="#0f9d8a", down="#e0475b",
    hero1="#13293d", hero2="#1f4b63", hero_sub="#bcd0de", grid="#e8edf2",
    normal="#8aa0b5", raised="#0f9d8a", line="#1565c0",
    good_bg="#d9f3ee", good_fg="#0a6b5d", bad_bg="#fde1e5", bad_fg="#a3243a",
    hold_bg="#e9eef3", hold_fg="#41566b",
)
DARK = dict(
    mode="dark", bg="#0e1621", side="#131e2b", card="#162232", border="#263548",
    ink="#e6edf5", muted="#8fa3b8", up="#26c6a2", down="#ff6b7f",
    hero1="#0b2a3d", hero2="#14566e", hero_sub="#a9c4d6", grid="#22324a",
    normal="#5d7389", raised="#26c6a2", line="#6aa9ff",
    good_bg="#0f3d36", good_fg="#5eead4", bad_bg="#4a1a24", bad_fg="#ff9aa9",
    hold_bg="#233447", hold_fg="#b6c7d8",
)


def detect_theme():
    try:
        t = st.context.theme.type          # Streamlit >= 1.46
        if t in ("light", "dark"):
            return t
    except Exception:
        pass
    return st.get_option("theme.base") or "light"


with st.sidebar:
    theme_pref = st.radio("Appearance", ["Auto", "Light", "Dark"], horizontal=True,
                          help="Auto follows the Streamlit theme (menu ⋮ → Settings).")
mode_theme = detect_theme() if theme_pref == "Auto" else theme_pref.lower()
P = DARK if mode_theme == "dark" else LIGHT

force_bg = f"""
.stApp, [data-testid="stHeader"] {{ background: {P['bg']}; color: {P['ink']}; }}
[data-testid="stSidebar"] {{ background: {P['side']}; }}
.stApp p, .stApp label, .stApp span, .stApp li, .stApp [data-testid="stMarkdownContainer"] {{ color: {P['ink']}; }}
.stApp [data-testid="stCaptionContainer"], .stApp small {{ color: {P['muted']}; }}
""" if theme_pref != "Auto" else ""

st.markdown(f"""
<style>
{force_bg}
.block-container {{ padding-top: 1.6rem; max-width: 1400px; }}
h1, h2, h3 {{ color: {P['ink']}; letter-spacing: -0.01em; }}
.hero {{ background: linear-gradient(120deg, {P['hero1']} 0%, {P['hero2']} 100%); color: #fff;
        padding: 22px 28px; border-radius: 14px; margin-bottom: 18px; border: 1px solid {P['border']}; }}
.hero h1 {{ color: #fff; margin: 0; font-size: 1.7rem; }}
.hero p {{ margin: 4px 0 0; color: {P['hero_sub']}; font-size: .95rem; }}
.kpi {{ background: {P['card']}; border: 1px solid {P['border']}; border-radius: 12px; padding: 14px 16px; height: 100%; }}
.kpi .l {{ color: {P['muted']}; font-size: .78rem; }}
.kpi .v {{ color: {P['ink']}; font-size: 1.4rem; font-weight: 700; margin-top: 2px; }}
.kpi .s {{ font-size: .8rem; margin-top: 2px; color: {P['muted']}; }}
.kpi.big {{ border: 2px solid {P['up']}; }}
.kpi.big .v {{ font-size: 1.9rem; }}
.pill {{ display:inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 600; font-size: .9rem; }}
.good {{ background:{P['good_bg']}; color:{P['good_fg']}; }} .bad {{ background:{P['bad_bg']}; color:{P['bad_fg']}; }}
.hold {{ background:{P['hold_bg']}; color:{P['hold_fg']}; }}
.co {{ display:flex; align-items:center; gap:16px; background:{P['card']}; border:1px solid {P['border']};
       border-radius:14px; padding:14px 18px; margin-bottom:14px; }}
.co .ini {{ width:52px; height:52px; border-radius:12px; flex:none; display:flex; align-items:center;
           justify-content:center; font-weight:700; font-size:1.1rem; color:#fff;
           background:linear-gradient(135deg,{P['hero1']},{P['hero2']}); }}
.co .n {{ color:{P['ink']}; font-size:1.3rem; font-weight:700; line-height:1.2; }}
.co .m {{ color:{P['muted']}; font-size:.85rem; margin-top:3px; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------
def inr(x):
    x = float(x)
    a = abs(x)
    if a >= 1e7:
        return f"₹{x / 1e7:,.2f} Cr"
    if a >= 1e5:
        return f"₹{x / 1e5:,.2f} L"
    return f"₹{x:,.0f}"


def kpi(col, label, value, sub="", big=False):
    col.markdown(f'<div class="kpi{" big" if big else ""}"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def rgba(hexc, a):
    h = hexc.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def asset_card(name, meta):
    ini = _html.escape("".join(w[0] for w in name.replace("&", " ").split()[:2]).upper() or "?")
    st.markdown(f'<div class="co"><div class="ini">{ini}</div><div><div class="n">{_html.escape(name)}</div>'
                f'<div class="m">{_html.escape(meta)}</div></div></div>', unsafe_allow_html=True)


def xirr(dates, amts):
    t = np.array([(d - dates[0]).days / 365.0 for d in dates], float)
    a = np.asarray(amts, float)

    def f(r):
        return float(np.sum(a / (1.0 + r) ** t))

    lo, hi = -0.9999, 10.0
    if f(lo) * f(hi) > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def get_valuation_signal(r):
    """Same bands as the Breakout & Valuation Analyzer."""
    if r <= 0.55: return "5th BUY"
    if r <= 0.64: return "4th BUY"
    if r <= 0.73: return "3rd BUY"
    if r <= 0.82: return "2nd BUY"
    if r <= 0.91: return "1st BUY"
    if r >= 1.45: return "5th Sell"
    if r >= 1.36: return "4th Sell"
    if r >= 1.27: return "3rd Sell"
    if r >= 1.18: return "2nd Sell"
    if r >= 1.09: return "1st Sell"
    return "HOLD"


def pill(sig):
    s = sig.upper()
    cls = "good" if "BUY" in s else "bad" if "SELL" in s else "hold"
    return f'<span class="pill {cls}">{sig}</span>'


# ------------------------------------------------------------
# Data: indices / stocks (Yahoo Finance) and mutual funds (mfapi.in)
# ------------------------------------------------------------
INDICES = [  # (group, display name, Yahoo ticker)
    ("Broad market", "Nifty 50", "^NSEI"), ("Broad market", "Sensex", "^BSESN"),
    ("Broad market", "Nifty Next 50", "^NSMIDCP"), ("Broad market", "Nifty 100", "^CNX100"),
    ("Broad market", "Nifty 200", "^CNX200"), ("Broad market", "Nifty 500", "^CRSLDX"),
    ("Broad market", "Nifty Midcap 50", "^NSEMDCP50"), ("Broad market", "Nifty Midcap 100", "^CNXMIDCAP"),
    ("Broad market", "Nifty Smallcap 100", "^CNXSC"),
    ("Broad market", "BSE 100", "BSE-100.BO"), ("Broad market", "BSE 200", "BSE-200.BO"),
    ("Broad market", "BSE 500", "BSE-500.BO"), ("Broad market", "BSE Midcap", "BSE-MIDCAP.BO"),
    ("Broad market", "BSE Smallcap", "BSE-SMLCAP.BO"),
    ("Sector", "Nifty Bank", "^NSEBANK"), ("Sector", "Nifty Financial Services", "^CNXFIN"),
    ("Sector", "Nifty PSU Bank", "^CNXPSUBANK"), ("Sector", "Nifty IT", "^CNXIT"),
    ("Sector", "Nifty Auto", "^CNXAUTO"), ("Sector", "Nifty Pharma", "^CNXPHARMA"),
    ("Sector", "Nifty FMCG", "^CNXFMCG"), ("Sector", "Nifty Metal", "^CNXMETAL"),
    ("Sector", "Nifty Energy", "^CNXENERGY"), ("Sector", "Nifty Realty", "^CNXREALTY"),
    ("Sector", "Nifty Media", "^CNXMEDIA"), ("Sector", "Nifty Infrastructure", "^CNXINFRA"),
    ("Theme", "Nifty PSE", "^CNXPSE"), ("Theme", "Nifty Commodities", "^CNXCMDT"),
    ("Theme", "Nifty Consumption", "^CNXCONSUM"), ("Theme", "Nifty Services Sector", "^CNXSERVICE"),
    ("Theme", "Nifty MNC", "^CNXMNC"),
    ("Global", "S&P 500", "^GSPC"), ("Global", "Nasdaq Composite", "^IXIC"), ("Global", "Dow Jones", "^DJI"),
    ("Global", "Russell 2000", "^RUT"), ("Global", "FTSE 100", "^FTSE"), ("Global", "DAX", "^GDAXI"),
    ("Global", "CAC 40", "^FCHI"), ("Global", "Nikkei 225", "^N225"), ("Global", "Hang Seng", "^HSI"),
    ("Global", "Shanghai Composite", "000001.SS"), ("Global", "KOSPI", "^KS11"),
    ("Global", "ASX 200", "^AXJO"), ("Global", "Straits Times", "^STI"),
]
INDEX_MAP = {name: (group, tick) for group, name, tick in INDICES}
CUSTOM_INDEX = "Custom ticker…"

MF_API = "https://api.mfapi.in/mf"
_UA = {"User-Agent": "Mozilla/5.0"}


def is_growth_plan(name):
    n = name.lower()
    return "growth" in n and not any(w in n for w in ("idcw", "dividend", "bonus", "payout", "reinvest"))


@st.cache_data(ttl=3600, show_spinner=False)
def mf_search(q):
    import requests
    r = requests.get(f"{MF_API}/search", params={"q": q}, timeout=15, headers=_UA)
    r.raise_for_status()
    res = r.json()
    if not isinstance(res, list):
        raise ValueError("unexpected response")
    return [{"code": int(x["schemeCode"]), "name": str(x["schemeName"]).strip()}
            for x in res if x.get("schemeCode") and x.get("schemeName")]


def parse_nav(payload):
    meta = payload.get("meta") or {}
    df = pd.DataFrame(payload.get("data") or [])
    if df.empty or not {"date", "nav"} <= set(df.columns):
        raise ValueError("no NAV data")
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    df = df.dropna(subset=["date", "nav"])
    df = df[df["nav"] > 0].drop_duplicates("date").set_index("date").sort_index()
    if df.empty:
        raise ValueError("no NAV data")
    return df["nav"].astype(float), meta


@st.cache_data(ttl=3600, show_spinner=False)
def load_fund(code):
    import requests
    r = requests.get(f"{MF_API}/{int(code)}", timeout=20, headers=_UA)
    r.raise_for_status()
    return parse_nav(r.json())


@st.cache_data(ttl=3600, show_spinner=False)
def load_yahoo(ticker, start, end):
    """Daily close exactly as the analyzer reads it (auto_adjust off). Raises when empty so failures are not cached."""
    df = yf.download(ticker, start=start, end=end, interval="1d", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df is None or df.empty:
        raise ValueError("no data")
    s = df["Close"].squeeze().dropna().astype(float).sort_index()
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    s = s[s > 0]
    if s.empty:
        raise ValueError("no data")
    return s


@st.cache_data(ttl=86400, show_spinner=False)
def stock_name(ticker):
    info = yf.Ticker(ticker).info or {}
    n = info.get("longName") or info.get("shortName")
    if not n:
        raise ValueError("no name")
    return n


def load_series(kind, code, start, end):
    """Daily price / NAV series from `start` to `end`."""
    if kind == "fund":
        s, _ = load_fund(code)
        return s.loc[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    s = load_yahoo(code, pd.Timestamp(start).strftime("%Y-%m-%d"), (pd.Timestamp(end) + timedelta(days=1)).strftime("%Y-%m-%d"))
    return s.loc[s.index <= pd.Timestamp(end)]


# ------------------------------------------------------------
# Valuation ratio and the SIP rule
# ------------------------------------------------------------
def monthly_ratios(close):
    """Average daily CMP / 124 DMA for each calendar month (needs >= 5 trading days). Index: Period[M]."""
    ratio = (close / close.rolling(124).mean()).dropna()
    g = ratio.groupby(ratio.index.to_period("M"))
    out = g.mean()
    return out[g.count() >= 5]


TIER_EDGES = [0.82, 0.73, 0.64, 0.55]       # same buy bands as the analyzer; tier 5 is everything below 0.55


def rule_table(top, raise_below, mults, skip=False, raise_on=True):
    """Ordered ratio bands -> multiplier of the normal SIP (0 = no SIP, 1 = normal SIP, above 1 = raised SIP).

    Normal style : `top` is the level at or above which the SIP is normal; the SIP is raised only below `raise_below`.
    Skip style   : `top` is the level at or above which there is no SIP at all.
    """
    rows = [{"lo": top, "hi": math.inf, "mult": 0.0 if skip else 1.0, "name": f"{top:.2f} and above"}]
    if not raise_on:
        rows.append({"lo": -math.inf, "hi": top, "mult": 1.0, "name": f"Below {top:.2f}"})
        return rows
    upper = top
    if raise_below < top:                                      # in between: normal SIP, no increase
        rows.append({"lo": raise_below, "hi": top, "mult": 1.0, "name": f"{raise_below:.2f} to {top:.2f}"})
        upper = raise_below
    for i, edge in enumerate(TIER_EDGES):
        if edge < upper:
            rows.append({"lo": edge, "hi": upper, "mult": mults[i], "name": f"{edge:.2f} to {upper:.2f}"})
            upper = edge
    rows.append({"lo": -math.inf, "hi": upper, "mult": mults[4], "name": f"Below {upper:.2f}"})
    return rows


def lookup(rules, ratio):
    for r in rules:
        if r["lo"] <= ratio < r["hi"]:
            return r
    return rules[-1]


def rule_label(mult):
    return "Skip this month" if mult == 0 else "Normal SIP" if mult == 1 else f"{mult:g}× normal SIP"


def build_plan(start_p, n, corpus, base, cur_p, ratio_of, rules, step, first_dt, first_px, skip_top=None, catch_up=False):
    """Month-by-month suggestion.

    Months up to and including the current month use the real ratio. Later months are shown at the normal SIP,
    because their ratio is not known yet. The corpus is split into
      * the money already committed: the normal SIP for every remaining month, plus any skipped SIPs still
        waiting to be invested (catch-up), and
      * a reserve (the rest of the corpus) that funds the extra amount in very cheap months.
    skip_top: set to the cut-off ratio when the 'invest only when cheap' style is on.
    catch_up: add the SIPs of skipped months to the next month that is invested.
    Also returns an 'Equal SIP' column: what a plain equal SIP every month would have put in.
    """
    rows, left, eq_left, owed = [], float(corpus), float(corpus), 0.0
    for i in range(n):
        p = start_p + i
        months_left = n - i
        known = p <= cur_p
        status = "Done" if p < cur_p else "This month" if p == cur_p else "Upcoming"
        ratio = ratio_of(p) if known else float("nan")
        eq_paid = min(base, eq_left)
        eq_left -= eq_paid
        base_paid = min(base, left)
        if not known:
            mult, band, sig = 1.0, "Set on the 1st trading day", ""
        elif math.isnan(ratio):
            mult, band, sig = (0.0 if skip_top is not None else 1.0), "No ratio data", ""
        else:
            rule = lookup(rules, ratio)
            mult, band, sig = rule["mult"], rule["name"], get_valuation_signal(ratio)
        extra, catch, note = 0.0, 0.0, ""
        if known and mult == 0.0:
            base_paid = 0.0
            if catch_up:
                owed += min(base, max(left - owed, 0.0))
            why = "no ratio data" if math.isnan(ratio) else f"ratio is at or above {skip_top:.2f}"
            note = f"Skipped: {why}" + (f" · {inr(owed)} waiting" if catch_up else "")
        else:
            if catch_up and owed > 0:
                catch = min(owed, max(left - base_paid, 0.0))
            if mult > 1.0:
                want = int(base * (mult - 1.0) / step + 0.5) * step
                cap = max(0.0, left - owed - base * months_left)
                extra = max(0.0, min(want, math.floor(cap / step) * step))
                if extra < want:
                    note = "Extra limited by the reserve"
            if base_paid < base:
                note = "Corpus used up" if base_paid <= 0 else "Corpus runs short"
            if not known and skip_top is not None and not note:
                note = f"Only if the ratio is below {skip_top:.2f}"
            if catch > 0:
                note = (note + " · " if note else "") + f"includes {inr(catch)} of skipped SIPs"
            owed = max(owed - catch, 0.0)
        sip = base_paid + catch + extra
        left -= sip
        rows.append({"Month": p.strftime("%b %Y"), "period": p, "Status": status,
                     "SIP date": first_dt.get(p, pd.NaT), "Price": first_px.get(p, np.nan),
                     "Ratio used": ratio, "Signal": sig, "Ratio band": band, "Multiplier": mult,
                     "Normal SIP": base_paid, "Catch-up": catch, "Extra": extra, "Suggested SIP": sip,
                     "Waiting": owed, "Corpus left": left, "Equal SIP": eq_paid, "Note": note})
    return pd.DataFrame(rows)


def compare_with_equal(plan, last_px, last_dt):
    """This plan vs a plain equal SIP every month, for months already executed."""
    d = plan[(plan["Status"] != "Upcoming") & plan["Price"].notna() & plan["SIP date"].notna()]
    if len(d) < 1:
        return None
    out = {"months": len(d)}
    for key, col in (("val", "Suggested SIP"), ("eq", "Equal SIP")):
        amt = d[col].to_numpy(float)
        units = float((amt / d["Price"].to_numpy(float)).sum())
        invested = float(amt.sum())
        value = units * last_px
        flows_d = [pd.Timestamp(x) for x in d["SIP date"]] + [pd.Timestamp(last_dt)]
        flows_a = list(-amt) + [value]
        out[key] = {"invested": invested, "units": units, "value": value,
                    "avg_cost": invested / units if units else float("nan"),
                    "xirr": xirr(flows_d, flows_a) if (len(d) >= 3 and invested > 0) else float("nan")}
    return out


# ------------------------------------------------------------
# Charts
# ------------------------------------------------------------
def style_fig(fig, title, height=380, ytitle=""):
    fig.update_layout(
        height=height, template="plotly_dark" if P["mode"] == "dark" else "plotly_white",
        paper_bgcolor=P["bg"], plot_bgcolor=P["bg"], font=dict(color=P["ink"]), hovermode="x unified",
        margin=dict(l=10, r=10, t=60, b=85),
        title=dict(text=title, x=0, xanchor="left", y=0.96, yanchor="top", font=dict(size=16, color=P["ink"])),
        legend=dict(orientation="h", x=0, y=-0.16, xanchor="left", yanchor="top"))
    fig.update_xaxes(gridcolor=P["grid"], tickformat="%b %Y")
    fig.update_yaxes(gridcolor=P["grid"], title=ytitle)
    return fig


def chart_ratio(plan, lines, shade_below):
    """lines: list of (ratio level, legend text, colour). The area below shade_below is the zone where SIPs are raised."""
    d = plan[plan["Ratio used"].notna()]
    fig = go.Figure()
    x = [p.to_timestamp() for p in d["period"]]
    fig.add_trace(go.Scatter(x=x, y=d["Ratio used"], mode="lines+markers", name="Ratio used for the month",
                             line=dict(color=P["line"], width=2), marker=dict(size=6),
                             hovertemplate="%{y:.3f}<extra>Ratio used</extra>"))
    for y, nm, col in lines:
        fig.add_hline(y=y, line=dict(color=col, width=1.4, dash="dash"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=nm, line=dict(color=col, width=1.4, dash="dash")))
    if len(d):
        ymin = min(float(d["Ratio used"].min()), shade_below) - 0.05
        fig.add_hrect(y0=ymin, y1=shade_below, fillcolor=rgba(P["raised"], 0.12), line_width=0)
    return style_fig(fig, "Monthly valuation ratio (previous month's average CMP / 124 DMA)", ytitle="Ratio")


def chart_sip(plan, base):
    x = [p.to_timestamp() for p in plan["period"]]
    known = (plan["Status"] != "Upcoming").to_numpy()
    op = [1.0 if k else 0.4 for k in known]
    fig = go.Figure()
    for col, nm, color in (("Normal SIP", "Normal SIP", P["normal"]), ("Catch-up", "Skipped SIPs added", P["line"]),
                           ("Extra", "Extra for a cheap month", P["raised"])):
        if col == "Normal SIP" or (plan[col] > 0).any():
            fig.add_trace(go.Bar(x=x, y=plan[col], name=nm, marker=dict(color=color, opacity=op),
                                 hovertemplate="₹%{y:,.0f}<extra>" + nm + "</extra>"))
    fig.add_hline(y=base, line=dict(color=P["muted"], width=1.4, dash="dash"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Normal SIP level", line=dict(color=P["muted"], width=1.4, dash="dash")))
    sk = plan[(plan["Status"] != "Upcoming") & (plan["Suggested SIP"] <= 0)]
    if len(sk):
        fig.add_trace(go.Scatter(x=[p.to_timestamp() for p in sk["period"]], y=[0] * len(sk), mode="markers",
                                 name="Skipped month", marker=dict(symbol="x", size=9, color=P["down"]),
                                 hovertemplate="No SIP this month<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.25)
    return style_fig(fig, "Suggested SIP each month (faded bars are months still to come)", ytitle="₹")


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------
today = date.today()
cur_p = pd.Period(today, "M")

with st.sidebar:
    st.header("Your plan")
    corpus = st.number_input("Total corpus (₹)", min_value=0, value=1200000, step=100000,
                             help="The money you have set aside for this SIP. It sits in a safe place until each SIP is due.")
    base_sip = st.number_input("Normal monthly SIP (₹)", min_value=0, value=25000, step=1000)
    months = int(st.number_input("SIP duration (months)", min_value=1, max_value=360, value=36, step=1))
    st.caption(f"= {months // 12} years {months % 12} months" if months % 12 else f"= {months // 12} years")
    start_in = st.date_input("First SIP month", value=today, min_value=date(2005, 1, 1),
                             help="Pick a past month to see how the rule would have worked. "
                                  "Any day in the month will do.")
    start_p = pd.Period(start_in, "M")
    st.caption(f"First SIP: {start_p.strftime('%b %Y')}")

    st.header("What to invest in")
    mode = st.radio("Valuation ratio of", ["Index", "Mutual fund", "Stock"], horizontal=True,
                    help="Pick the asset your SIP goes into. Its ratio decides the amount each month.")
    kind, code, asset_name, asset_meta = None, None, "", ""
    if mode == "Index":
        choice = st.selectbox("Index", [n for _, n, _ in INDICES] + [CUSTOM_INDEX], help="Type in the box to search.")
        if choice == CUSTOM_INDEX:
            t = st.text_input("Yahoo Finance ticker", placeholder="e.g. ^NSEI or BSE-500.BO").strip().upper()
            if t:
                kind, code, asset_name, asset_meta = "yahoo", t, t, "Custom index · " + t
        else:
            grp, tick = INDEX_MAP[choice]
            kind, code, asset_name, asset_meta = "yahoo", tick, choice, f"{grp} index · {tick}"
    elif mode == "Stock":
        sym = st.text_input("NSE stock symbol", value="RELIANCE", help="For example RELIANCE. Add .BO for BSE.").strip().upper()
        if sym:
            if not sym.startswith("^") and "." not in sym:
                sym += ".NS"
            kind, code, asset_name, asset_meta = "yahoo", sym, sym.replace(".NS", ""), "Stock · " + sym
    else:
        mf_q = st.text_input("Search fund", placeholder="e.g. parag parikh flexi cap", help="Type part of the scheme name.")
        growth_only = st.checkbox("Growth plans only", value=True,
                                  help="Hides IDCW / dividend plans, whose NAV drops on payouts.")
        code_in = st.text_input("Or enter AMFI scheme code", placeholder="e.g. 122639")
        if code_in.strip().isdigit():
            kind, code = "fund", int(code_in.strip())
            asset_name, asset_meta = f"Scheme {code}", "Mutual fund"
        elif len(mf_q.strip()) >= 3:
            failed = False
            try:
                found = mf_search(mf_q.strip())
            except Exception:
                found, failed = [], True
                st.error("Fund search is unavailable right now. Try again, or enter a scheme code.")
            if growth_only:
                found = [x for x in found if is_growth_plan(x["name"])] or found
            found = sorted(found, key=lambda x: (0 if "direct" in x["name"].lower() else 1, len(x["name"])))[:100]
            if found:
                names = {x["code"]: x["name"] for x in found}
                code = st.selectbox("Fund", list(names), format_func=lambda c: names[c])
                kind, asset_name, asset_meta = "fund", names[code], f"Mutual fund · Scheme code {code}"
            elif not failed:
                st.caption("No funds found. Try fewer or different words.")
        else:
            st.caption("Type at least 3 letters of the fund name.")

    st.header("SIP rule")
    style = st.radio("SIP style", ["Normal SIP, raise when cheap", "Invest only when cheap"],
                     help="Normal SIP: invest every month, and put in more only when the ratio is low. "
                          "Invest only when cheap: invest only in months when the ratio is below your level, "
                          "and skip the other months.")
    skip_mode = style.startswith("Invest only")
    if not skip_mode:
        top = st.number_input("Normal SIP when ratio is at or above", min_value=0.50, max_value=2.00, value=1.00, step=0.01,
                              format="%.2f", key="top_link")
        raise_on = True
        catch_up = False
    else:
        top = st.number_input("Invest only when ratio is below", min_value=0.50, max_value=2.00, value=1.00, step=0.01,
                              format="%.2f", key="top_skip",
                              help="Months with a ratio at or above this level get no SIP. Exactly equal is skipped.")
        catch_up = st.checkbox("Invest skipped months' SIPs in the next SIP month", value=True,
                               help="Example: with a 50,000 SIP, if January and February are skipped, March gets "
                                    "50,000 + 100,000 = 150,000. Untick to simply drop the skipped SIPs.")
        raise_on = st.checkbox("Also raise the SIP when it is very cheap", value=True,
                               help="Keeps the extra-SIP steps below the level set next. Untick for a flat normal SIP "
                                    "in every month you invest.")
    raise_below = st.number_input("Raise the SIP only when ratio is below", min_value=0.30, max_value=1.50, value=0.90,
                                  step=0.01, format="%.2f", disabled=not raise_on, key="raise_below",
                                  help="Between this level and the one above, the SIP stays normal.")
    with st.expander("How much to raise it", expanded=False):
        st.caption("Multiplier on your normal SIP. 1.5× means 50% more.")
        mults = [st.number_input(lbl, min_value=1.0, max_value=10.0, value=v, step=0.25, key=f"m{i}", disabled=not raise_on)
                 for i, (lbl, v) in enumerate((("Ratio 0.82 up to the trigger", 1.5), ("0.73 to 0.82", 2.0),
                                               ("0.64 to 0.73", 2.5), ("0.55 to 0.64", 3.0), ("Below 0.55", 4.0)))]
    step = int(st.selectbox("Round the extra amount to", [100, 500, 1000, 5000], index=1, format_func=lambda v: f"₹{v:,}"))
    run = st.button("Plan my SIPs", type="primary", use_container_width=True)

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown('<div class="hero"><h1>Valuation-linked SIP Planner</h1>'
            '<p>Turn a valuation rule into a SIP amount for every month · '
            'amounts follow the monthly CMP / 124 DMA ratio</p></div>', unsafe_allow_html=True)

if "ran" not in st.session_state:
    st.session_state.ran = False
if run:
    st.session_state.ran = True
if not st.session_state.ran:
    st.info("Enter your corpus, normal SIP and duration in the sidebar, choose what you invest in, then select **Plan my SIPs**.")
    st.stop()

# ------------------------------------------------------------
# Validate
# ------------------------------------------------------------
if corpus <= 0 or base_sip <= 0:
    st.error("Enter a corpus and a normal monthly SIP greater than zero.")
    st.stop()
if base_sip > corpus:
    st.error("The normal SIP is larger than the whole corpus.")
    st.stop()
if raise_on and raise_below > top:
    st.error("The 'raise below' ratio must not be higher than the ratio set above it.")
    st.stop()
if kind is None:
    st.info("Choose an index, stock or fund in the sidebar first.")
    st.stop()

# ------------------------------------------------------------
# Load data and build the plan
# ------------------------------------------------------------
fetch_from = start_p.to_timestamp() - timedelta(days=460)      # ~124 trading days of warm-up + the month before the start
with st.spinner("Loading price history…"):
    try:
        close = load_series(kind, code, fetch_from, today)
        if close.empty:
            raise ValueError("empty")
        if kind == "yahoo" and mode == "Stock":
            try:
                asset_name = stock_name(code)
            except Exception:
                pass
        if kind == "fund":
            try:
                asset_name = load_fund(code)[1].get("scheme_name") or asset_name
            except Exception:
                pass
    except Exception:
        st.error(f"Could not load price history for {asset_name or code}. Check the choice and try again in a minute. "
                 "Some less common Yahoo tickers have no data.")
        st.stop()

mr = monthly_ratios(close)
per = close.index.to_period("M")
grp_close = close.groupby(per)
first_px = grp_close.first().to_dict()
first_dt = {p: s.index[0] for p, s in grp_close}
latest_ratio = float((close / close.rolling(124).mean()).dropna().iloc[-1]) if len(close) >= 124 else float("nan")

rules = rule_table(top, raise_below, mults, skip=skip_mode, raise_on=raise_on)


def ratio_of(p):
    return float(mr.get(p - 1, float("nan")))


plan = build_plan(start_p, months, float(corpus), float(base_sip), cur_p, ratio_of, rules, step, first_dt, first_px,
                  skip_top=top if skip_mode else None, catch_up=catch_up)

asset_card(asset_name, asset_meta + f" · data to {close.index[-1]:%d %b %Y}")

normal_cost = base_sip * months
reserve = corpus - normal_cost
if reserve < 0:
    st.warning(f"Your corpus covers the normal SIP for only **{int(corpus // base_sip)} of {months} months** "
               f"({inr(normal_cost)} needed, {inr(corpus)} available). The plan stops paying when the corpus runs out, "
               "and there is no reserve for extra SIPs. Raise the corpus or lower the SIP.")

# ------------------------------------------------------------
# This month
# ------------------------------------------------------------
cur_rows = plan.index[plan["Status"] == "This month"]
live_ratio = ratio_of(cur_p)
rl = None if math.isnan(live_ratio) else lookup(rules, live_ratio)
st.subheader(f"This month · {cur_p.strftime('%B %Y')}")
c = st.columns(4)
if rl is None:
    kpi(c[0], "Ratio used this month", "n/a", "Not enough history to work it out")
    kpi(c[1], "Rule that applies", "Skip this month" if skip_mode else "Normal SIP", "No ratio data")
else:
    kpi(c[0], "Ratio used this month", f"{live_ratio:.3f}", f"{(cur_p - 1).strftime('%b %Y')} average · {pill(get_valuation_signal(live_ratio))}")
    kpi(c[1], "Rule that applies", rule_label(rl["mult"]), f"Ratio band: {rl['name']}")
if len(cur_rows):
    ci = int(cur_rows[0])
    r0 = plan.loc[ci]
    if r0["Suggested SIP"] <= 0 and r0["Note"].startswith("Skipped"):
        sub = r0["Note"]
    elif r0["Extra"] > 0 or r0["Catch-up"] > 0:
        parts = [f"{inr(r0['Normal SIP'])} normal"]
        if r0["Catch-up"] > 0:
            parts.append(f"{inr(r0['Catch-up'])} skipped SIPs")
        if r0["Extra"] > 0:
            parts.append(f"{inr(r0['Extra'])} extra")
        sub = " + ".join(parts)
    else:
        sub = "Normal SIP, no extra" + (f" · {r0['Note']}" if r0["Note"] else "")
    kpi(c[2], "Suggested SIP this month", inr(r0["Suggested SIP"]), sub, big=True)
    kpi(c[3], "Corpus left after this month", inr(r0["Corpus left"]),
        f"{inr(max(r0['Corpus left'] - r0['Waiting'] - base_sip * (months - ci - 1), 0))} of it is spare for extra SIPs")
else:
    end_p = start_p + months - 1
    kpi(c[2], "Suggested SIP this month", "—", f"Your plan runs {start_p.strftime('%b %Y')} to {end_p.strftime('%b %Y')}, so this month is outside it")
    kpi(c[3], "Today's CMP / 124 DMA", f"{latest_ratio:.3f}" if not math.isnan(latest_ratio) else "n/a", "Live ratio, for reference")
st.caption("Each month's ratio is the average of the previous month's daily CMP / 124 DMA, the same number your analyzer uses "
           "for the signal on the first trading day. Invest on or after the 1st trading day of the month.")
st.write("")

# ------------------------------------------------------------
# Plan summary
# ------------------------------------------------------------
known = plan[plan["Status"] != "Upcoming"]
spent = float(known["Suggested SIP"].sum())
extra_used = float(known["Extra"].sum())
skipped_n = int(((known["Suggested SIP"] <= 0) & (known["Note"].str.startswith("Skipped"))).sum())
left_now = float(corpus - spent)
waiting_now = float(known["Waiting"].iloc[-1]) if len(known) else 0.0
reserve_left = max(float(plan["Corpus left"].iloc[-1]), 0.0)
k = st.columns(5)
kpi(k[0], "Total corpus", inr(corpus), f"{inr(base_sip)} a month for {months} months")
kpi(k[1], "Most you'd need for normal SIPs" if skip_mode else "Needed for normal SIPs", inr(normal_cost),
    "If every month turns out cheap" if skip_mode else "Always kept aside")
kpi(k[2], "Reserve for extra SIPs", inr(max(reserve, 0)), "Corpus minus normal SIPs")
kpi(k[3], "Extra invested so far", inr(extra_used), f"{inr(reserve_left)} of the reserve still unused")
kpi(k[4], "Invested so far", inr(spent),
    f"{len(known) - skipped_n} SIPs in {len(known)} months" + (f" · {skipped_n} skipped" if skip_mode else "")
    + f" · {inr(left_now)} corpus left" + (f" · {inr(waiting_now)} skipped SIPs waiting" if waiting_now > 0 else ""))
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["Month by month", "Rule card", "Charts", "Compared with equal SIP"])

with tab1:
    show = plan.copy()
    show["Status"] = show["Status"].map({"Done": "✅ Done", "This month": "👉 This month", "Upcoming": "⏳ Upcoming"})
    show["SIP date"] = show["SIP date"].apply(lambda d: d.strftime("%d-%m-%Y") if pd.notna(d) else "—")
    show["Multiplier"] = show["Multiplier"].map(lambda m: "Skip" if m == 0 else f"{m:g}×")
    cols = ["Month", "Status", "SIP date", "Ratio used", "Signal", "Ratio band", "Multiplier", "Normal SIP"]
    if catch_up:
        cols.append("Catch-up")
    cols += ["Extra", "Suggested SIP"]
    if catch_up:
        cols.append("Waiting")
    cols += ["Corpus left", "Note"]
    money = {c_: st.column_config.NumberColumn(format="₹%.0f")
             for c_ in ("Normal SIP", "Catch-up", "Extra", "Suggested SIP", "Waiting", "Corpus left")}
    st.dataframe(show[cols], hide_index=True, use_container_width=True,
                 column_config={**money, "Ratio used": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Past and current months use the real ratio. Future months show the normal SIP for now"
               + (f", to be invested only if that month's ratio is below {top:.2f}" if skip_mode else "; their extra amount is decided on the 1st trading day of that month")
               + ". Corpus left is after that month's SIP."
               + (" 'Catch-up' is the SIP of earlier skipped months, and 'Waiting' is what is still to be invested." if catch_up else ""))
    csv = plan.drop(columns=["period"]).to_csv(index=False).encode()
    st.download_button("Download plan (CSV)", csv, "sip_plan.csv", "text/csv")

with tab2:
    st.markdown("**What you invest at each ratio** (using your normal SIP of " + inr(base_sip) + ")")
    rt = pd.DataFrame([{"Ratio": r["name"], "Rule": rule_label(r["mult"]),
                        "SIP if the reserve allows": base_sip * r["mult"]} for r in rules])
    st.dataframe(rt, hide_index=True, use_container_width=True,
                 column_config={"SIP if the reserve allows": st.column_config.NumberColumn(format="₹%.0f")})
    if skip_mode:
        st.markdown(f"""
- **Only when cheap.** At {top:.2f} and above there is no SIP that month. Below {top:.2f} you invest the normal SIP.
""" + (f"""- **Skipped SIPs are invested later.** Each skipped month's SIP is added to the next month you invest. For example, with a {inr(base_sip)} SIP, if two months are skipped, the third gets {inr(base_sip * 3)} (the raised amount, if that month is very cheap, comes on top). Any skipped SIPs still waiting when the plan ends stay in your corpus.""" if catch_up else """- **Skipped money is not lost.** A skipped month spends nothing, so its normal SIP stays in the corpus and adds to the reserve that can fund extra SIPs later.""") + f"""
- **Raised when very cheap.** """ + (f"Below {raise_below:.2f} the SIP goes up in steps as the ratio falls." if raise_on else "Switched off: every month you invest, the SIP is the normal amount.") + f"""
- **Corpus protected.** The normal SIP for every remaining month, and any skipped SIPs waiting to be invested, are always kept aside first, so extra amounts never use up that money.
- **Unused corpus.** Money not invested stays with you. Park it in a liquid or short-term debt fund until needed.
""")
    else:
        st.markdown(f"""
- **Never reduced.** At {top:.2f} and above you put in the normal SIP, and the SIP also stays normal down to {raise_below:.2f}.
- **Raised only when cheap.** Below {raise_below:.2f} the SIP goes up in steps as the ratio falls.
- **Corpus protected.** The normal SIP for every remaining month is always kept aside first. Extra amounts come only from the
  reserve ({inr(max(reserve, 0))} now), so a long stretch of cheap months can use up the reserve but never the money for your normal SIPs.
- **Unused corpus.** Money not used for SIPs stays with you. Park it in a liquid or short-term debt fund until needed.
""")

with tab3:
    cfg = {"displaylogo": False, "scrollZoom": True}
    if plan["Ratio used"].notna().any():
        if skip_mode:
            lines = [(top, f"No SIP at {top:.2f} and above", P["down"])]
            if raise_on:
                lines.append((raise_below, f"SIP raised below {raise_below:.2f}", P["raised"]))
        else:
            lines = [(top, f"Normal SIP at {top:.2f} and above", P["muted"]),
                     (raise_below, f"SIP raised below {raise_below:.2f}", P["raised"])]
        st.plotly_chart(chart_ratio(plan, lines, raise_below if raise_on else top), use_container_width=True, config=cfg, key="c_ratio")
    else:
        st.info("No month in the plan has a ratio yet.")
    st.plotly_chart(chart_sip(plan, base_sip), use_container_width=True, config=cfg, key="c_sip")

with tab4:
    cmp_ = compare_with_equal(plan, float(close.iloc[-1]), close.index[-1])
    if cmp_ is None or cmp_["months"] < 2:
        st.info("This comparison needs at least two completed months. Pick an earlier first SIP month to test the rule on past data.")
    else:
        v, e = cmp_["val"], cmp_["eq"]
        diff = v["invested"] - e["invested"]
        a = st.columns(4)
        kpi(a[0], "Money invested vs equal SIP", f"{'+' if diff >= 0 else '−'}{inr(abs(diff))}", f"{inr(v['invested'])} vs {inr(e['invested'])}")
        kpi(a[1], "Average cost per unit",
            f"{v['avg_cost']:,.2f}" if not math.isnan(v["avg_cost"]) else "n/a",
            (f"Equal SIP: {e['avg_cost']:,.2f}" + (f" · {(v['avg_cost'] / e['avg_cost'] - 1) * 100:+.1f}%" if not math.isnan(v["avg_cost"]) else ""))
            if not math.isnan(e["avg_cost"]) else "")
        kpi(a[2], "Value today", inr(v["value"]), f"Equal SIP: {inr(e['value'])}")
        kpi(a[3], "Return (XIRR)", f"{v['xirr'] * 100:.1f}% a year" if not math.isnan(v["xirr"]) else "n/a",
            f"Equal SIP: {e['xirr'] * 100:.1f}% a year" if not math.isnan(e["xirr"]) else "Equal SIP: n/a")
        st.caption(f"Based on {cmp_['months']} completed months, buying at the first trading day's price and valuing at the "
                   f"latest price ({close.index[-1]:%d %b %Y}). The equal SIP puts the normal amount in every month. "
                   + (("Skipped SIPs are invested in the next SIP month, so the money goes in later but is not dropped. " if catch_up else
                       "Skipped months keep their money uninvested, so compare average cost and return, not just the value. ")
                      if skip_mode else "The raised SIP puts in more money, so compare average cost and return, not just the value. ")
                   + "Past results do not predict future returns.")

st.caption("This tool turns your own rule into monthly amounts. It does not predict markets, and it ignores taxes, exit loads and "
           "transaction costs. Data: Yahoo Finance and mfapi.in (AMFI). For research only, not investment advice.")
